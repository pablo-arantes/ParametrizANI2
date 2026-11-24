"""
Conformer generation at an arbitrary ``d``-dimensional dihedral target.

This is the production form of the strategy Phase 1 selected by benchmark
(``reports/conformer_benchmark.md``, DESIGN.md 4 and 4.1).  The decision is
made; this module implements it rather than re-opening it.

The decided default: (a)+(c) multi-start RDKit sequential
--------------------------------------------------------

For each of ``n_starts`` **genuinely different** starting structures - a fresh
ETKDG seed *and* a preset of every non-driven rotamer - do

1. embed with ETKDGv3, MMFF-clean the embedding;
2. preset the non-driven rotamers (the hidden variables that make the
   ``d``-dimensional surface multi-valued);
3. ``rdMolTransforms.SetDihedralDeg`` on each **acyclic** driven torsion in
   turn (the order is provably irrelevant: a rotation about ``j-k`` fixes ``j``
   and ``k``, so other torsions are rotation invariants - measured to
   ``<= 1.1e-13`` deg in the benchmark);
4. verify all ``d`` achieved angles;
5. MMFF minimization with ``MMFFAddTorsionConstraint`` on **all** ``d``
   torsions (including the endocyclic ones, which cannot be set rigidly);
6. verify all ``d`` again plus the structural integrity of the result;

then keep the start whose **reference** energy is lowest.

Why multi-start and not warm start
----------------------------------

The decisive metric is the gap to the lowest branch found at the same target
(kcal/mol; the fit tolerance is 0.05):

===========================  ============  ===========  ==============
policy                       butanol d=2   CCSSCO d=3   ring_mixed d=2
===========================  ============  ===========  ==============
(a) single start                   0.280        0.160            0.331
(b) warm start, nearest            0.369        0.189            3.161
(b) warm, best of 4                0.369        0.107            3.161
**(a) x 4 = (c)**                  0.001        0.066            0.034
(b) warm + (a) x 4                 0.001        0.065            0.000
===========================  ============  ===========  ==============

Warm start's ``~0.000`` kcal/mol hysteresis is a **trap**: it is reproducibly
on the wrong branch, the offset is target-dependent (sd 0.538, max 1.720 on
butanol) so the fitted global constant cannot absorb it, and nothing in the
data warns you.  Warm start is therefore available as an *extra member of the
multi-start set and never as a replacement* (:func:`make_generator`,
``include_warm_start``).  It earns its cost where a fresh embed cannot reach
the target at all: +48 percentage points of the ring grid, and staying inside
the reference optimizer's pull range at high ``d``.

Position constraints
--------------------

v1 pins every atom with ``MMFFAddPositionConstraint(idx, 0.05, 200)``.  That
measurably **hurts** acyclic systems (``delta`` p95 1.69 vs 1.50 on butanol,
3.70 vs 2.78 on CCSSCO) because it stops MMFF from relieving the strain
``SetDihedralDeg`` just created.  They are **off by default** and enabled only
when a driven torsion is endocyclic, in the rethought ``"ring_relaxed"`` split
described in :class:`ConformerSettings` (DESIGN.md 11.3 item 2).

Rings
-----

* ``>= 2`` fitted torsions sharing one SSSR ring is **refused** with
  :class:`RingPolicyError`.  Four independent lines of evidence (DESIGN.md
  11.3): unrestrained, two adjacent endocyclic torsions of cyclohexylmethanol
  occupy 16 of 144 bins = 11% of the 2D torus in isolated clusters; the
  ring-size series never exceeds 54% (Z-cyclooctene, v1's own test case,
  12.5%); driving one gives ``|corr| = 0.83`` with another and a worst miss of
  75 deg, past which the ``1-cos`` restraint is stationary and the point is
  lost; and under forcing only 12.5-31% of the grid is reachable, spanning
  54-70 kcal/mol.
* **One** endocyclic torsion per ring is supported and then requires a warm
  start, a reachability pre-scan (:func:`ring_reachability_prescan`) and an
  ``energy_cap``: the reachable set spans 88 kcal/mol on cyclohexylmethanol,
  so a cap is mandatory, not optional.

The chirality-check trap, carried over verbatim
-----------------------------------------------

Comparing the signed volume at **all** 4-coordinate atoms against a template
from a *different* ETKDG embedding flagged **100%** of points as chirality
inversions in the benchmark's first run: ETKDG is free to place the three
hydrogens of a methyl group in either handedness.  Across embeddings,
stereochemistry may only be compared at genuine stereocentres
(:func:`potential_stereocenters`).  Within one embedding (generator output vs.
the geometry optimized from it) every 4-coordinate atom *is* comparable, and
that is what catches real umbrella inversion - which is why
:func:`compare_structures` takes ``parity_atoms`` explicitly instead of
guessing.

No silent failures
------------------

Every generator returns a :class:`GenerationResult` with ``ok`` and a
``reason``; a failure is logged and returned, never retried in a loop
(DESIGN.md 4.1 fallback 4).  :meth:`GeometrySource.geometry_at`, the adapter
the driver calls, raises :class:`GeneratorFailure` carrying that reason, which
:class:`parametrizani2.driver.PointComputer` stores as
``SamplePoint(ok=False, reason=...)``.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from .topology import measure_dihedral
from .types import DihedralSpec, periodic_distance, wrap_deg

logger = logging.getLogger(__name__)

__all__ = [
    # documented defaults
    "DEFAULT_N_STARTS",
    "DEFAULT_BASE_SEED",
    "ROTAMER_PRESETS",
    "DEFAULT_GEN_TOL_DEG",
    "DEFAULT_RING_GEN_TOL_DEG",
    "DEFAULT_MMFF_TORSION_FORCE",
    "DEFAULT_MAX_STEP_DEG",
    "V1_POSITION_CONSTRAINT",
    "RING_POSITION_CONSTRAINT",
    "RING_BOND_STRAIN_LIMIT",
    "BOND_STRAIN_LIMIT",
    "CLASH_RATIO_LIMIT",
    # errors
    "ConformerError",
    "GeneratorFailure",
    "RingPolicyError",
    "MoleculeMismatchError",
    # geometry / integrity
    "measure_quartets",
    "angle_errors",
    "max_angle_error",
    "min_nonbonded_distance",
    "potential_stereocenters",
    "StructureFingerprint",
    "fingerprint",
    "StructureDiff",
    "compare_structures",
    # molecule
    "MoleculeContext",
    # rings
    "RingPolicy",
    "driven_ring_memberships",
    "check_ring_policy",
    "ring_reachability_prescan",
    # starts
    "StartSpec",
    "RotamerTorsion",
    "discover_rotamers",
    "nondriven_rotamer_torsions",
    "recommended_n_starts",
    "build_starts",
    # generators
    "ConformerSettings",
    "GenerationResult",
    "verify_generated",
    "RDKitSequentialGenerator",
    "WarmStartGenerator",
    "MultiStartGenerator",
    "make_generator",
    # the CLI stage factory (docs/api/cli.md)
    "context_from_prep",
    "make_geometry_source",
]


# ==========================================================================
# documented scientific defaults
# ==========================================================================

#: Number of genuinely different starts.  **Validated for ``d = 2``**
#: (0.001 kcal/mol mean gap, 100% on the best branch) and **not for ``d = 3``**
#: (0.066 mean / 0.347 p95 / 78% best branch): ``CH3CH2SSCH2OH`` has two
#: non-driven rotamers and four presets of one of them is not enough.  Going
#: from 1 to 2 starts buys almost nothing (0.280 -> 0.261); the jump is at 4,
#: because what matters is covering the hidden-rotamer space.  Scale it with
#: the non-driven rotamer count via :func:`recommended_n_starts`.
DEFAULT_N_STARTS = 4

#: ETKDG seed of start 0; start ``k`` uses ``DEFAULT_BASE_SEED + 97 * k``
#: (the benchmark's spacing, kept so runs are comparable).
DEFAULT_BASE_SEED = 1000

#: Preset values cycled over the non-driven rotamers.  ``0`` deg is eclipsed
#: and unphysical on purpose - it is a *different basin to start MMFF from*,
#: not a conformer we keep.  With one rotamer and ``n_starts = 4`` this
#: reproduces the benchmark's presets exactly.
ROTAMER_PRESETS = (60.0, 180.0, -60.0, 0.0)

#: Acceptance tolerance on the generated geometry's driven angles, degrees.
#: ``SetDihedralDeg`` hits the target to 5.7e-14 deg; what this tolerates is
#: the subsequent restrained MMFF minimization.
DEFAULT_GEN_TOL_DEG = 1.0

#: Same, when a driven torsion is endocyclic.  The ring cannot be set rigidly,
#: so MMFF's torsion restraint has to pull it: warm start arrives within
#: 5.4 deg median / 14.8 deg p95 on the benchmark's ring grid, and the
#: reference optimizer finishes the job from there.
DEFAULT_RING_GEN_TOL_DEG = 15.0

#: ``MMFFAddTorsionConstraint`` force constant (RDKit's own units).
DEFAULT_MMFF_TORSION_FORCE = 1000.0

#: Maximum per-torsion change per warm-start step, degrees (DESIGN.md 4,
#: strategy (b)).
DEFAULT_MAX_STEP_DEG = 15.0

#: v1's ``MMFFAddPositionConstraint(idx, 0.05, 200)`` - ``(tolerance A, force)``.
V1_POSITION_CONSTRAINT = (0.05, 200.0)

#: v1's weakened constraint for ring atoms, ``(tolerance A, force)``.
RING_POSITION_CONSTRAINT = (0.5, 20.0)

#: ``|dL|/L0`` above which a *ring* bond counts as a destroyed ring.
RING_BOND_STRAIN_LIMIT = 0.10

#: ``|dL|/L0`` above which any bond counts as broken.
BOND_STRAIN_LIMIT = 0.15

#: Smallest allowed (1-4 or further) interatomic distance divided by the sum of
#: covalent radii.
CLASH_RATIO_LIMIT = 1.0

#: Tolerance on the *rigid* ``SetDihedralDeg`` step, degrees.  The benchmark
#: measured 5.7e-14 deg across 24 embeddings per system, so anything above
#: this means the call did not take effect, not that it was imprecise.
_SET_DIHEDRAL_TOL_DEG = 1.0e-6


# ==========================================================================
# errors
# ==========================================================================


class ConformerError(Exception):
    """Base class for every error raised by this module."""


class GeneratorFailure(ConformerError):
    """One point could not be generated.

    Carries the machine-readable ``reason`` that goes into
    :attr:`parametrizani2.types.SamplePoint.reason`.  Raised only by the
    ``geometry_at`` adapters, because
    :class:`parametrizani2.driver.GeometrySource` signals failure by raising;
    the ``generate`` methods return it as data instead.
    """

    def __init__(self, reason: str, result: Optional["GenerationResult"] = None):
        super().__init__(reason)
        self.reason = reason
        self.result = result


class RingPolicyError(ConformerError):
    """Two or more fitted torsions share an SSSR ring - refused.

    DESIGN.md 11.3, confirmed on four independent lines of evidence.  Also
    raised when a single endocyclic torsion is requested without the warm
    start or without the mandatory ``energy_cap``.
    """


class MoleculeMismatchError(ConformerError):
    """A geometry does not match the molecule it is supposed to belong to."""


# ==========================================================================
# geometry measurement and structural integrity
# ==========================================================================
#
# Dihedral *measurement* is topology.measure_dihedral (one convention for the
# whole package: IUPAC sign, wrapped to [-180, 180), identical to RDKit's
# GetDihedralDeg and to OpenMM).  It raises on a collinear or degenerate
# torsion; here that is turned into NaN so that the caller can report it with
# a specific reason instead of propagating an exception from the middle of a
# batch - every consumer checks finiteness explicitly.


def measure_quartets(
    positions: np.ndarray, quartets: Iterable[Sequence[int]]
) -> Tuple[float, ...]:
    """Dihedrals of ``quartets`` on ``positions``, NaN where undefined.

    NaN means "collinear, degenerate or non-finite input", and every caller in
    this package tests for it: ``nan > tol`` is ``False``, so an unchecked NaN
    would read as success (DESIGN.md 6, the silent-failure class).
    """
    out: List[float] = []
    for q in quartets:
        i, j, k, l = (int(x) for x in q)
        try:
            out.append(measure_dihedral(positions, i, j, k, l))
        except (ValueError, IndexError):
            out.append(float("nan"))
    return tuple(out)


def angle_errors(achieved, target) -> np.ndarray:
    """Per-component ``|achieved - target|`` on the circle, degrees."""
    return np.abs(
        wrap_deg(np.asarray(achieved, dtype=float) - np.asarray(target, dtype=float))
    )


def max_angle_error(achieved, target) -> float:
    """Largest per-component circular error, degrees; NaN propagates."""
    e = angle_errors(achieved, target)
    return float(np.max(e)) if e.size else 0.0


#: Covalent radii (Angstrom) for the elements ANI-2x and GAFF cover.
COVALENT_RADII: Dict[int, float] = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39,
}
_DEFAULT_RADIUS = 0.80


def min_nonbonded_distance(
    mol, positions: np.ndarray, min_path: int = 3
) -> Tuple[float, Tuple[int, int]]:
    """Smallest distance between atoms separated by ``>= min_path`` bonds.

    ``min_path = 3`` means 1-4 and beyond, i.e. pairs a torsion rotation can
    legitimately bring together; 1-2 and 1-3 distances are set by the bonds and
    angles and are checked by the bond-strain test instead.
    """
    from rdkit import Chem

    P = np.asarray(positions, dtype=float)
    D = Chem.GetDistanceMatrix(mol)
    best = (float("inf"), (-1, -1))
    n = P.shape[0]
    for i in range(n):
        d = np.linalg.norm(P - P[i], axis=1)
        for j in range(i + 1, n):
            if D[i, j] < min_path:
                continue
            if d[j] < best[0]:
                best = (float(d[j]), (i, j))
    return best


def potential_stereocenters(mol) -> Set[int]:
    """Atoms that are, or could be, tetrahedral stereocentres.

    The only atoms at which a parity comparison is meaningful **across
    different embeddings** - see the module docstring's chirality trap.
    """
    from rdkit import Chem

    out: Set[int] = set()
    try:
        for e in Chem.FindPotentialStereo(Chem.Mol(mol)):
            if str(e.type).endswith("Atom_Tetrahedral"):
                out.add(int(e.centeredOn))
    except Exception:  # pragma: no cover - older RDKit
        for idx, _ in Chem.FindMolChiralCenters(
            Chem.Mol(mol), includeUnassigned=True, useLegacyImplementation=False
        ):
            out.add(int(idx))
    return out


def _chiral_parity(positions: np.ndarray, center: int, nbrs: Sequence[int]) -> int:
    """Sign of the signed volume of three neighbours around ``center``.

    A topological invariant of a 4-coordinate atom's embedding: it can only
    change by umbrella inversion or by breaking a bond.  ``0`` means "too
    planar to call", which is itself the signature of an inversion in progress.
    """
    P = np.asarray(positions, dtype=float)
    a = P[nbrs[0]] - P[center]
    b = P[nbrs[1]] - P[center]
    c = P[nbrs[2]] - P[center]
    v = float(np.dot(np.cross(a, b), c))
    return int(np.sign(v)) if abs(v) > 1e-6 else 0


@dataclass
class StructureFingerprint:
    """Enough to tell "different molecule" from "different conformer"."""

    bond_lengths: Dict[Tuple[int, int], float]
    parities: Dict[int, int]
    cip_atoms: Tuple[Tuple[int, str], ...]
    cip_bonds: Tuple[Tuple[Tuple[int, int], str], ...]
    ring_bond_lengths: Dict[Tuple[int, int], float] = field(default_factory=dict)


def fingerprint(mol, positions: np.ndarray) -> StructureFingerprint:
    """Fingerprint ``positions`` using ``mol`` only for connectivity.

    The coordinates come from ``positions``, so one template molecule can
    fingerprint many geometries.
    """
    from rdkit import Chem

    P = np.asarray(positions, dtype=float)
    if P.shape[0] != mol.GetNumAtoms():
        raise MoleculeMismatchError(
            f"geometry has {P.shape[0]} atoms, molecule has {mol.GetNumAtoms()}"
        )
    lengths: Dict[Tuple[int, int], float] = {}
    ring_lengths: Dict[Tuple[int, int], float] = {}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        key = (min(i, j), max(i, j))
        lengths[key] = float(np.linalg.norm(P[i] - P[j]))
        if b.IsInRing():
            ring_lengths[key] = lengths[key]

    parities: Dict[int, int] = {}
    for a in mol.GetAtoms():
        nb = sorted(x.GetIdx() for x in a.GetNeighbors())
        if len(nb) == 4:
            parities[a.GetIdx()] = _chiral_parity(P, a.GetIdx(), nb[:3])

    work = Chem.Mol(mol)
    conf = work.GetConformer()
    for i in range(work.GetNumAtoms()):
        conf.SetAtomPosition(i, [float(x) for x in P[i]])
    Chem.AssignStereochemistryFrom3D(work)
    cip_a = tuple(
        (a.GetIdx(), a.GetPropsAsDict().get("_CIPCode", str(a.GetChiralTag())))
        for a in work.GetAtoms()
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED or a.HasProp("_CIPCode")
    )
    cip_b = tuple(
        ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), str(b.GetStereo()))
        for b in work.GetBonds()
        if b.GetStereo() != Chem.BondStereo.STEREONONE
    )
    return StructureFingerprint(lengths, parities, cip_a, cip_b, ring_lengths)


@dataclass
class StructureDiff:
    """What changed between a reference fingerprint and a geometry."""

    max_bond_strain: float = 0.0
    max_ring_bond_strain: float = 0.0
    n_parity_flips: int = 0
    global_reflection: bool = False
    stereo_changed: bool = False
    clash_ratio: float = float("inf")
    clash_pair: Tuple[int, int] = (-1, -1)
    finite: bool = True

    @property
    def problems(self) -> List[str]:
        """Machine-readable problem labels, worst first; empty means clean."""
        out: List[str] = []
        if not self.finite:
            out.append("geometry_not_finite")
        if self.clash_ratio < CLASH_RATIO_LIMIT:
            out.append("steric_clash")
        if self.max_ring_bond_strain > RING_BOND_STRAIN_LIMIT:
            out.append("ring_problem")
        elif self.max_bond_strain > BOND_STRAIN_LIMIT:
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
    *,
    clash_min_path: int = 3,
    parity_atoms: Optional[Iterable[int]] = None,
) -> StructureDiff:
    """Compare a geometry against a reference fingerprint.

    Parameters
    ----------
    parity_atoms
        Restricts the chirality comparison.  ``None`` means *every*
        4-coordinate atom, which is **only valid when ``ref`` and
        ``positions`` describe the same embedding** (generator output vs. the
        geometry optimized from it) - that is the comparison that catches
        umbrella inversion.  Across independent embeddings pass
        :func:`potential_stereocenters`, or 100% of points will be flagged.
    """
    P = np.asarray(positions, dtype=float)
    diff = StructureDiff()
    if not np.all(np.isfinite(P)):
        diff.finite = False
        diff.clash_ratio = float("nan")
        return diff

    fp = fingerprint(mol, P)
    strains: List[float] = []
    ring_strains: List[float] = []
    for key, l0 in ref.bond_lengths.items():
        length = fp.bond_lengths[key]
        s = abs(length - l0) / max(l0, 1e-6)
        strains.append(s)
        if key in ref.ring_bond_lengths:
            ring_strains.append(s)
    diff.max_bond_strain = float(max(strains)) if strains else 0.0
    diff.max_ring_bond_strain = float(max(ring_strains)) if ring_strains else 0.0

    keys = (
        set(ref.parities)
        if parity_atoms is None
        else (set(ref.parities) & {int(a) for a in parity_atoms})
    )
    flips = [k for k in keys if fp.parities.get(k, 0) != ref.parities[k]]
    diff.n_parity_flips = len(flips)
    nonzero = [k for k in keys if ref.parities[k] != 0]
    diff.global_reflection = bool(
        nonzero
        and len(flips) == len(nonzero)
        and all(fp.parities.get(k, 0) == -ref.parities[k] for k in nonzero)
    )
    diff.stereo_changed = (fp.cip_atoms != ref.cip_atoms) or (
        fp.cip_bonds != ref.cip_bonds
    )

    dist, pair = min_nonbonded_distance(mol, P, min_path=clash_min_path)
    if pair[0] >= 0:
        zi = mol.GetAtomWithIdx(pair[0]).GetAtomicNum()
        zj = mol.GetAtomWithIdx(pair[1]).GetAtomicNum()
        rsum = COVALENT_RADII.get(zi, _DEFAULT_RADIUS) + COVALENT_RADII.get(
            zj, _DEFAULT_RADIUS
        )
        diff.clash_ratio = float(dist / rsum) if np.isfinite(dist) else float("inf")
    diff.clash_pair = pair
    return diff


# ==========================================================================
# the molecule and its driven torsions
# ==========================================================================


@dataclass
class MoleculeContext:
    """The molecule, its driven torsions and everything derived from them.

    Picklable by construction (it carries a molblock, not an RDKit object) so
    that one can be shipped to a worker process; the RDKit molecule, the
    template fingerprint and the stereocentre set are rebuilt lazily and
    dropped on pickling.

    Attributes
    ----------
    molblock
        The molecule **with explicit hydrogens and one 3D conformer**.  The
        atom order of this molblock is the index order of every quartet in the
        project, and it must match the prmtop ``mm.py`` loads.
    dihedrals
        The driven quartets, 0-based, in fit order.
    names
        Human-readable labels, one per driven torsion.
    """

    molblock: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    names: Tuple[str, ...] = ()

    # lazy caches, never pickled
    _mol: Any = field(default=None, repr=False, compare=False)
    _fp: Any = field(default=None, repr=False, compare=False)
    _stereo: Any = field(default=None, repr=False, compare=False)

    # -- construction ----------------------------------------------------

    @classmethod
    def from_rdkit(
        cls,
        mol,
        dihedrals: Sequence[Sequence[int]],
        names: Sequence[str] = (),
    ) -> "MoleculeContext":
        """From an RDKit molecule that already has explicit Hs and a conformer."""
        from rdkit import Chem

        if mol.GetNumConformers() == 0:
            raise ValueError("MoleculeContext needs a molecule with a 3D conformer")
        if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            logger.warning(
                "molecule has no explicit hydrogens; atom indices will not match "
                "an AddHs() molecule or a prmtop"
            )
        return cls(
            molblock=Chem.MolToMolBlock(mol, kekulize=True),
            dihedrals=tuple(tuple(int(i) for i in q) for q in dihedrals),
            names=tuple(str(n) for n in names),
        )

    @classmethod
    def from_smiles(
        cls,
        smiles: str,
        dihedrals: Sequence[Sequence[int]],
        names: Sequence[str] = (),
        *,
        random_seed: int = 0xC0FFEE,
    ) -> "MoleculeContext":
        """Embed ``smiles`` once (ETKDGv3 + MMFF) and use it as the template.

        Heavy atoms keep their SMILES order under ``AddHs``, which is what
        makes literal index quartets stable.
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(random_seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"ETKDG failed to embed {smiles!r}")
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        return cls.from_rdkit(mol, dihedrals, names)

    @classmethod
    def from_specs(
        cls, mol_or_smiles, specs: Sequence[DihedralSpec], **kwargs
    ) -> "MoleculeContext":
        """Build from a list of :class:`~parametrizani2.types.DihedralSpec`."""
        dihedrals = [tuple(int(i) for i in s.indices) for s in specs]
        names = [s.name or f"t{i}" for i, s in enumerate(specs)]
        if isinstance(mol_or_smiles, str):
            return cls.from_smiles(mol_or_smiles, dihedrals, names, **kwargs)
        return cls.from_rdkit(mol_or_smiles, dihedrals, names, **kwargs)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_mol"] = None
        state["_fp"] = None
        state["_stereo"] = None
        return state

    # -- derived data ----------------------------------------------------

    @property
    def d(self) -> int:
        """Number of driven dihedrals."""
        return len(self.dihedrals)

    @property
    def mol(self):
        """The RDKit template molecule (cached, rebuilt from the molblock)."""
        if self._mol is None:
            from rdkit import Chem

            mol = Chem.MolFromMolBlock(self.molblock, removeHs=False)
            if mol is None:
                raise MoleculeMismatchError("could not rebuild the molecule")
            self._validate(mol)
            self._mol = mol
        return self._mol

    def _validate(self, mol) -> None:
        n = mol.GetNumAtoms()
        for q, name in zip(self.dihedrals, self.labels):
            if len(set(q)) != 4:
                raise ValueError(f"driven torsion {name} needs 4 distinct atoms: {q}")
            for i in q:
                if not 0 <= i < n:
                    raise ValueError(
                        f"driven torsion {name}: atom {i} outside [0, {n - 1}]"
                    )
            for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3])):
                if mol.GetBondBetweenAtoms(int(a), int(b)) is None:
                    raise ValueError(
                        f"driven torsion {name} is not a proper torsion: "
                        f"no bond {a}-{b}"
                    )

    @property
    def labels(self) -> Tuple[str, ...]:
        """Names, padded with ``t<k>`` where none was given."""
        return tuple(
            self.names[k] if k < len(self.names) else f"t{k}" for k in range(self.d)
        )

    @property
    def numbers(self) -> Tuple[int, ...]:
        """Atomic numbers in index order (what ASE needs)."""
        return tuple(int(a.GetAtomicNum()) for a in self.mol.GetAtoms())

    @property
    def template_positions(self) -> np.ndarray:
        """The template conformer's coordinates, Angstrom."""
        return np.asarray(self.mol.GetConformer().GetPositions(), dtype=float)

    @property
    def template_fingerprint(self) -> StructureFingerprint:
        """Fingerprint of the template geometry (cached)."""
        if self._fp is None:
            self._fp = fingerprint(self.mol, self.template_positions)
        return self._fp

    @property
    def stereocenters(self) -> Set[int]:
        """Genuine tetrahedral stereocentres (cached)."""
        if self._stereo is None:
            self._stereo = potential_stereocenters(self.mol)
        return self._stereo

    @property
    def ring_bond_flags(self) -> Tuple[bool, ...]:
        """Per driven torsion: is its **central bond** in a ring?

        This - not "all four atoms are in a ring" - is what decides the code
        path: ``SetDihedralDeg`` refuses exactly the ring-bond case, and it is
        also the criterion the benchmark's exocyclic/endocyclic split uses.
        """
        mol = self.mol
        out = []
        for q in self.dihedrals:
            bond = mol.GetBondBetweenAtoms(int(q[1]), int(q[2]))
            out.append(bool(bond is not None and bond.IsInRing()))
        return tuple(out)

    @property
    def has_ring_torsion(self) -> bool:
        """True if any driven torsion is endocyclic."""
        return any(self.ring_bond_flags)

    @property
    def ring_atoms(self) -> Set[int]:
        """Every atom in any ring."""
        return {a.GetIdx() for a in self.mol.GetAtoms() if a.IsInRing()}

    @property
    def driven_atoms(self) -> Set[int]:
        """Every atom named by a driven torsion."""
        return {int(i) for q in self.dihedrals for i in q}

    # -- measurement -----------------------------------------------------

    def measure(self, positions: np.ndarray) -> Tuple[float, ...]:
        """Driven dihedrals of ``positions``, degrees, NaN where undefined."""
        return measure_quartets(positions, self.dihedrals)

    def check(
        self,
        positions: np.ndarray,
        reference: Optional[StructureFingerprint] = None,
        *,
        same_embedding: bool = False,
    ) -> StructureDiff:
        """Structural integrity of ``positions``.

        ``same_embedding=True`` compares every 4-coordinate atom (umbrella
        inversion); the default compares only genuine stereocentres, which is
        the only valid comparison across embeddings.
        """
        ref = self.template_fingerprint if reference is None else reference
        return compare_structures(
            self.mol,
            positions,
            ref,
            parity_atoms=None if same_embedding else self.stereocenters,
        )


# ==========================================================================
# ring policy (DESIGN.md 11.3)
# ==========================================================================


def driven_ring_memberships(
    ctx: MoleculeContext,
) -> Dict[int, List[int]]:
    """``SSSR ring index -> driven torsion indices whose central bond is in it``.

    Only rings that contain a driven **central bond** are listed; a torsion
    that merely touches a ring (an exocyclic torsion onto a ring atom) does
    not count, because it can be set rigidly and does not drive the ring.
    """
    mol = ctx.mol
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    out: Dict[int, List[int]] = {}
    for k, q in enumerate(ctx.dihedrals):
        j, kk = int(q[1]), int(q[2])
        bond = mol.GetBondBetweenAtoms(j, kk)
        if bond is None or not bond.IsInRing():
            continue
        for r_idx, ring in enumerate(rings):
            if j in ring and kk in ring:
                out.setdefault(r_idx, []).append(k)
    return out


@dataclass
class RingPolicy:
    """Outcome of :func:`check_ring_policy`."""

    #: driven torsion indices whose central bond is endocyclic
    endocyclic: Tuple[int, ...] = ()
    #: ``ring index -> driven torsion indices`` for rings carrying any
    ring_torsions: Dict[int, List[int]] = field(default_factory=dict)
    #: warm start is mandatory
    requires_warm_start: bool = False
    #: ``energy_cap`` is mandatory
    requires_energy_cap: bool = False
    #: the reachability pre-scan is mandatory before spending reference time
    requires_prescan: bool = False

    @property
    def is_ring_case(self) -> bool:
        return bool(self.endocyclic)


def check_ring_policy(
    ctx: MoleculeContext,
    *,
    has_warm_start: bool = False,
    energy_cap: Optional[float] = None,
    strict: bool = True,
) -> RingPolicy:
    """Refuse the ill-posed ring cases; state the requirements for the rest.

    Raises
    ------
    RingPolicyError
        * if two or more fitted torsions share one SSSR ring.  Two adjacent
          endocyclic torsions of a 6-ring occupy 11% of the 2D torus and
          **no ring size rescues it** (cyclohexane 5.6%, Z-cyclooctene -
          v1's own validated test case - 12.5%, cyclododecane 53.5%); driving
          one drags the others (``|corr|`` up to 0.83, worst miss 75 deg, past
          which the ``1-cos`` restraint is stationary and the point is lost);
          and under forcing only 12.5-31% of the grid is reachable spanning
          54-70 kcal/mol.  There is no 2D surface there to fit.
        * if a single endocyclic torsion is requested without a warm start, or
          without ``energy_cap`` (the reachable set spans 88 kcal/mol on
          cyclohexylmethanol, so the cap is mandatory).

    ``strict=False`` downgrades the *single*-endocyclic requirements to
    warnings - it never downgrades the two-in-one-ring refusal.
    """
    memberships = driven_ring_memberships(ctx)
    shared = {r: ks for r, ks in memberships.items() if len(ks) >= 2}
    if shared:
        detail = "; ".join(
            "ring %d carries %s"
            % (r, ", ".join(ctx.labels[k] for k in sorted(ks)))
            for r, ks in sorted(shared.items())
        )
        raise RingPolicyError(
            "refusing to drive two or more fitted torsions inside one ring "
            f"({detail}). Two adjacent endocyclic torsions of a 6-ring reach "
            "11% of the 2D torus and no ring size rescues it (Z-cyclooctene "
            "12.5%, cyclododecane 53.5%); driving one drags the others "
            "(|corr| 0.83, worst miss 75 deg) and only 12.5-31% of a 30 deg "
            "grid is reachable, spanning 54-70 kcal/mol. See DESIGN.md 11.3. "
            "Fit one endocyclic torsion per ring, or use a CMAP-style 2D "
            "correction instead of the additive torsion form."
        )

    endocyclic = tuple(k for k, flag in enumerate(ctx.ring_bond_flags) if flag)
    policy = RingPolicy(
        endocyclic=endocyclic,
        ring_torsions={r: sorted(ks) for r, ks in memberships.items()},
        requires_warm_start=bool(endocyclic),
        requires_energy_cap=bool(endocyclic),
        requires_prescan=bool(endocyclic),
    )
    if not endocyclic:
        return policy

    problems: List[str] = []
    if not has_warm_start:
        problems.append(
            "a single endocyclic torsion requires the warm-start member of the "
            "multi-start set: on the benchmark's 30 deg ring grid a fresh embed "
            "reaches 33% of the nodes against 81% for warm start "
            "(make_generator(..., include_warm_start=True, mm_driver=...))"
        )
    if energy_cap is None:
        problems.append(
            "a single endocyclic torsion requires an energy_cap: the reachable "
            "set spans 88 kcal/mol of reference energy on cyclohexylmethanol "
            "(p95 80 kcal/mol above the minimum), which is far outside anything "
            "a torsion fit should be weighted on"
        )
    if problems:
        message = "endocyclic driven torsion(s) %s: %s" % (
            ", ".join(ctx.labels[k] for k in endocyclic),
            "; ".join(problems),
        )
        if strict:
            raise RingPolicyError(message)
        logger.warning("%s", message)
    return policy


def ring_reachability_prescan(
    generator: "GeometrySourceLike",
    ctx: MoleculeContext,
    targets: Sequence[Sequence[float]],
    *,
    hints: Optional[Sequence[Optional["GeometryHintLike"]]] = None,
    scorer: Optional[Callable[[Sequence[float], np.ndarray], Optional[float]]] = None,
) -> Dict[str, Any]:
    """Which of ``targets`` the generator can reach at all, before any reference time.

    Mandatory for endocyclic torsions (DESIGN.md 11.3): on the benchmark's
    ring grids **8 of 24 target points were unreachable by any strategy**, and
    67% of the 144-node grid was unreachable by v1's ring path.  Running it
    first turns that into a number the user sees instead of a silently
    truncated surface.

    This is the *generator-only* scan by default, which is cheap (no reference
    optimization).  Pass ``scorer`` to also run the reference side and get the
    energy spread that sets ``energy_cap`` - that is how the benchmark's
    33%/81% figures were produced.

    Returns
    -------
    dict
        ``n``, ``n_reachable``, ``fraction``, ``reasons`` (counts),
        ``per_target`` and, with a ``scorer``, ``energy_range`` and
        ``energy_p95_above_min``.
    """
    per_target: List[Dict[str, Any]] = []
    reasons: Dict[str, int] = {}
    energies: List[float] = []
    for i, target in enumerate(targets):
        hint = hints[i] if hints is not None and i < len(hints) else None
        res = generator.generate(target, hint)
        row: Dict[str, Any] = {
            "target": tuple(float(x) for x in target),
            "ok": bool(res.ok),
            "reason": res.reason,
            "max_err": res.max_err,
        }
        if res.ok and scorer is not None:
            score = scorer(target, res.positions)
            row["e_ref"] = score
            if score is None or not math.isfinite(float(score)):
                row["ok"] = False
                row["reason"] = row["reason"] or "reference_failed"
            else:
                energies.append(float(score))
        if not row["ok"]:
            key = str(row["reason"] or "unknown")
            reasons[key] = reasons.get(key, 0) + 1
        per_target.append(row)

    n = len(per_target)
    n_ok = sum(1 for r in per_target if r["ok"])
    out: Dict[str, Any] = {
        "n": n,
        "n_reachable": n_ok,
        "fraction": (n_ok / n) if n else float("nan"),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "per_target": per_target,
        "d": ctx.d,
        "endocyclic": tuple(
            ctx.labels[k] for k, flag in enumerate(ctx.ring_bond_flags) if flag
        ),
        "generator": getattr(generator, "name", "unknown"),
    }
    if energies:
        e = np.asarray(energies, dtype=float)
        out["energy_range"] = float(e.max() - e.min())
        out["energy_p95_above_min"] = float(np.percentile(e - e.min(), 95))
    logger.info(
        "ring reachability pre-scan: %d/%d targets reachable (%.0f%%)%s",
        n_ok,
        n,
        100.0 * out["fraction"] if n else float("nan"),
        ""
        if "energy_range" not in out
        else f", reachable E_ref spans {out['energy_range']:.1f} kcal/mol",
    )
    return out


# ==========================================================================
# the multi-start set
# ==========================================================================


@dataclass(frozen=True)
class RotamerTorsion:
    """One non-driven rotatable torsion: a hidden variable of the surface.

    ``symmetric`` marks a rotor whose rotation is a *symmetry operation* of the
    molecule - an end carrying three or more equivalent terminal substituents
    (a methyl, ``CF3``, ``NH3+``).  Its period is 120 deg, so presetting it at
    60/180/-60 produces the **same** conformer three times and wastes three of
    the four starts.  Such rotors are excluded from the preset list by default.
    """

    indices: Tuple[int, int, int, int]
    symmetric: bool = False
    period_deg: float = 360.0


def discover_rotamers(ctx: MoleculeContext) -> List[RotamerTorsion]:
    """Every non-driven rotatable torsion, classified, asymmetric first.

    A bond qualifies when it is single, acyclic, not a driven central bond, and
    both ends carry at least one other neighbour (so a torsion exists).
    Hydroxyl and methyl rotors **are** found even though RDKit's strict
    rotatable-bond SMARTS excludes them - those are exactly the rotamers the
    benchmark had to preset by hand.  The representative torsion is chosen
    deterministically: highest atomic number, then lowest index, on each side.
    """
    from rdkit import Chem

    mol = ctx.mol
    driven_bonds = {tuple(sorted((int(q[1]), int(q[2])))) for q in ctx.dihedrals}
    found: List[RotamerTorsion] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if tuple(sorted((j, k))) in driven_bonds:
            continue
        side_j = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx() != k]
        side_k = [a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors() if a.GetIdx() != j]
        if not side_j or not side_k:
            continue

        def pick(atoms: Sequence[int]) -> int:
            return sorted(
                atoms, key=lambda i: (-mol.GetAtomWithIdx(i).GetAtomicNum(), i)
            )[0]

        period = 360.0
        for side in (side_j, side_k):
            equivalent = (
                len(side) >= 3
                and len({mol.GetAtomWithIdx(i).GetAtomicNum() for i in side}) == 1
                and all(mol.GetAtomWithIdx(i).GetDegree() == 1 for i in side)
            )
            if equivalent:
                period = min(period, 360.0 / len(side))
        found.append(
            RotamerTorsion(
                indices=(pick(side_j), j, k, pick(side_k)),
                symmetric=period < 360.0,
                period_deg=period,
            )
        )
    # asymmetric rotors first (they are the ones worth presetting), then by
    # central bond, so the enumeration is deterministic
    found.sort(key=lambda r: (r.symmetric, r.indices[1], r.indices[2], r.indices))
    return found


def nondriven_rotamer_torsions(
    ctx: MoleculeContext, *, include_symmetric: bool = False
) -> List[Tuple[int, int, int, int]]:
    """The torsions to preset, asymmetric first (see :func:`discover_rotamers`).

    These hidden variables are what make a ``d``-dimensional surface
    multi-valued.  Hysteresis is *physical*, not numerical: ANI-2x energies are
    bit-identical under random rigid motion in both float32 and float64, so the
    0.78 kcal/mol (``d = 2``) and 4.20 kcal/mol (``d = 3``) single-start spreads
    are entirely these rotamers.  Covering them is the whole point of
    multi-start.

    ``include_symmetric=False`` (the default) drops methyl-like rotors, whose
    120 deg period makes three of the four presets identical.  On 1-butanol
    this leaves ``(2, 3, 4, 14)`` - the hydroxyl - and on ``CH3CH2SSCH2OH``
    ``(3, 4, 5, 13)``, which are exactly the rotamers the benchmark chose by
    hand.
    """
    return [
        r.indices
        for r in discover_rotamers(ctx)
        if include_symmetric or not r.symmetric
    ]


def recommended_n_starts(n_rotamers: int, *, cap: int = 16) -> int:
    """How many starts the non-driven rotamer count argues for.

    ``max(DEFAULT_N_STARTS, len(ROTAMER_PRESETS) ** n_rotamers)``, capped at
    ``cap``.  ``n_rotamers`` is meant to be the number of rotors actually being
    preset, i.e. ``len(nondriven_rotamer_torsions(ctx))``.

    .. warning::

       **This formula is an extrapolation, not a measurement.**  The benchmark
       validated ``n_starts = 4`` at ``d = 2`` with one effective non-driven
       rotamer (0.001 kcal/mol gap, 100% best branch) and showed the same 4 are
       *not* enough at ``d = 3`` (0.066 mean / 0.347 p95, 78% best branch) -
       and that shortfall is **not** explained by the rotor count, since
       ``CH3CH2SSCH2OH`` has the same single asymmetric rotor as 1-butanol.
       The 8- and 16-start sweep that would locate the knee was not run (the
       benchmark's own first follow-up), so at ``d >= 3`` raise ``n_starts``
       deliberately rather than trusting this number.  It stays configurable.
    """
    if n_rotamers <= 0:
        return DEFAULT_N_STARTS
    return int(
        min(int(cap), max(DEFAULT_N_STARTS, len(ROTAMER_PRESETS) ** int(n_rotamers)))
    )


@dataclass(frozen=True)
class StartSpec:
    """One member of the multi-start set: an ETKDG seed plus rotamer presets."""

    index: int
    seed: int
    presets: Tuple[float, ...] = ()

    @property
    def label(self) -> str:
        if not self.presets:
            return f"start{self.index}(seed={self.seed})"
        vals = ",".join(f"{v:.0f}" for v in self.presets)
        return f"start{self.index}(seed={self.seed},rot={vals})"


def build_starts(
    n_starts: int,
    n_rotamers: int,
    *,
    base_seed: int = DEFAULT_BASE_SEED,
) -> List[StartSpec]:
    """``n_starts`` genuinely different starts.

    Start ``k`` gets a fresh ETKDG seed ``base_seed + 97 * k`` **and** preset
    ``ROTAMER_PRESETS[(k // 4 ** r) % 4]`` for rotamer ``r``, so the presets
    enumerate the rotamer product in an odometer order and the first four
    starts differ in the first rotamer - which is what the benchmark measured.
    """
    if int(n_starts) < 1:
        raise ValueError(f"n_starts must be >= 1, got {n_starts}")
    base = len(ROTAMER_PRESETS)
    out: List[StartSpec] = []
    for k in range(int(n_starts)):
        presets = tuple(
            ROTAMER_PRESETS[(k // (base ** r)) % base] for r in range(int(n_rotamers))
        )
        out.append(StartSpec(index=k, seed=int(base_seed) + 97 * k, presets=presets))
    return out


# ==========================================================================
# settings and results
# ==========================================================================


@dataclass
class ConformerSettings:
    """Every scientific knob of the generator, explicit and recorded.

    Attributes
    ----------
    n_starts
        Members of the multi-start set.  See :data:`DEFAULT_N_STARTS` for what
        is and is not validated, and :func:`recommended_n_starts` for scaling
        it with the non-driven rotamer count.
    base_seed
        ETKDG seed of start 0.
    include_warm_start
        Append a warm-start member to the multi-start set.  ``"auto"`` means
        "only when a driven torsion is endocyclic", where it is mandatory.
        It is **never** a replacement for the RDKit members.
    position_constraints
        ``"auto"`` (default) - off for acyclic systems, ``"ring_relaxed"``
        when a driven torsion is endocyclic;
        ``"off"`` - no ``MMFFAddPositionConstraint`` at all, which is what the
        benchmark recommends for acyclic systems (v1's constraints make
        ``delta`` p95 *worse*: 1.69 vs 1.50 and 3.70 vs 2.78);
        ``"ring_relaxed"`` - weak ``RING_POSITION_CONSTRAINT`` on ring atoms
        that are **not** part of a driven torsion, nothing else pinned.  This
        is the rethink DESIGN.md 11.3 item 2 asks for: v1's strict
        ``(0.05, 200)`` on non-ring atoms pins an acyclic driven torsion's
        terminals so the ring cannot relax against it;
        ``"v1"`` - v1's split verbatim (every non-ring atom at
        ``V1_POSITION_CONSTRAINT``, ring atoms at
        ``RING_POSITION_CONSTRAINT``), kept for comparison only.
    tol_deg
        Acceptance tolerance on the generated driven angles.  ``None`` selects
        :data:`DEFAULT_GEN_TOL_DEG`, or :data:`DEFAULT_RING_GEN_TOL_DEG` when a
        driven torsion is endocyclic.
    energy_cap
        Reference energies above ``min + energy_cap`` are rejected by the
        multi-start selector.  Mandatory for endocyclic torsions.
    selection
        ``"e_ref"`` (the decision: keep the start with the lowest reference
        energy) or ``"mmff"`` (keep the lowest restrained-MMFF energy; cheap,
        **not** the validated policy, and warned about).
    max_step_deg
        Warm-start step cap.
    twist_mode
        ``"mm"`` - let the OpenMM restraint pull at every step;
        ``"rdkit"`` - rigidly rotate the whole branch with ``SetDihedralDeg``
        first, then relax.  The benchmark found them indistinguishable
        (0.001-0.01 kcal/mol on every metric).  v1's ``ase_a4`` variant - ASE
        ``set_dihedral`` with no ``mask``, which moves **only atom 4** and
        leaves its substituents behind, stretching bonds by 5-31% - is a bug
        and is deliberately **not** reproduced here.
    """

    n_starts: int = DEFAULT_N_STARTS
    base_seed: int = DEFAULT_BASE_SEED
    include_warm_start: Any = "auto"        # bool | "auto"
    position_constraints: str = "auto"      # auto | off | ring_relaxed | v1
    tol_deg: Optional[float] = None
    energy_cap: Optional[float] = None
    selection: str = "e_ref"                # e_ref | mmff
    mmff_torsion_force: float = DEFAULT_MMFF_TORSION_FORCE
    mmff_max_rounds: int = 10
    mmff_max_iterations: int = 1000
    max_step_deg: float = DEFAULT_MAX_STEP_DEG
    twist_mode: str = "mm"                  # mm | rdkit
    clash_min_path: int = 3
    #: refuse the ill-posed ring cases at construction time
    enforce_ring_policy: bool = True

    def resolved_tol_deg(self, ctx: MoleculeContext) -> float:
        if self.tol_deg is not None:
            return float(self.tol_deg)
        return (
            DEFAULT_RING_GEN_TOL_DEG if ctx.has_ring_torsion else DEFAULT_GEN_TOL_DEG
        )

    def resolved_position_constraints(self, ctx: MoleculeContext) -> str:
        if self.position_constraints != "auto":
            if self.position_constraints not in ("off", "ring_relaxed", "v1"):
                raise ValueError(
                    "position_constraints must be auto|off|ring_relaxed|v1, got "
                    f"{self.position_constraints!r}"
                )
            return self.position_constraints
        return "ring_relaxed" if ctx.has_ring_torsion else "off"

    def resolved_include_warm_start(self, ctx: MoleculeContext) -> bool:
        if self.include_warm_start == "auto":
            return bool(ctx.has_ring_torsion)
        return bool(self.include_warm_start)


@dataclass
class GenerationResult:
    """What a generator produced at one target, success or failure.

    ``ok=False`` always carries a machine-readable ``reason``; nothing is
    dropped silently and nothing is retried.
    """

    ok: bool = False
    reason: str = ""
    positions: Optional[np.ndarray] = None
    angles: Tuple[float, ...] = ()
    max_err: float = float("nan")
    #: angles immediately after ``SetDihedralDeg``, before any minimization
    angles_after_set: Optional[Tuple[float, ...]] = None
    max_err_after_set: float = float("nan")
    strategy: str = ""
    start_label: str = ""
    score: Optional[float] = None
    wall_time: float = 0.0
    #: the per-start results, when this came from :class:`MultiStartGenerator`
    candidates: List["GenerationResult"] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


# structural protocols, documented but not imported (no circular dependency on
# driver.py or mm.py)
GeometryHintLike = Any     #: anything with ``.target`` and ``.positions``
GeometrySourceLike = Any   #: anything with ``.generate()`` and ``.geometry_at()``
TorsionDriverLike = Any    #: ``mm.RestrainedMinimizer``-shaped: ``.drive()``


def verify_generated(
    ctx: MoleculeContext,
    res: GenerationResult,
    positions: np.ndarray,
    target: Sequence[float],
    tol_deg: float,
    t0: float,
) -> GenerationResult:
    """The verification tail every generator shares; fills ``res`` and returns it.

    In order: finite coordinates, measurable angles, structural integrity
    against the template (chirality at genuine stereocentres only, because the
    template is a different embedding), then the angle tolerance.  Each failure
    sets a distinct ``reason``; nothing is accepted on a NaN.
    """
    if not np.all(np.isfinite(positions)):
        res.reason = "gen_geometry_not_finite"
        res.wall_time = time.time() - t0
        return res
    res.positions = positions
    res.angles = ctx.measure(positions)
    res.max_err = max_angle_error(res.angles, target)
    if not np.isfinite(res.max_err):
        res.reason = "gen_angle_undefined"
        res.wall_time = time.time() - t0
        return res
    diff = ctx.check(positions)
    res.meta.update(
        bond_strain=diff.max_bond_strain,
        ring_bond_strain=diff.max_ring_bond_strain,
        clash_ratio=diff.clash_ratio,
        parity_flips=diff.n_parity_flips,
    )
    problems = diff.problems
    if problems:
        res.reason = "gen_" + problems[0]
        res.wall_time = time.time() - t0
        return res
    if res.max_err > tol_deg:
        res.reason = f"gen_target_not_reached:{res.max_err:.2f}deg>{tol_deg:g}"
        res.wall_time = time.time() - t0
        return res
    res.ok = True
    res.wall_time = time.time() - t0
    return res


# ==========================================================================
# (a) RDKit sequential
# ==========================================================================


class RDKitSequentialGenerator:
    """ETKDG embed -> ``SetDihedralDeg`` per torsion -> restrained MMFF.

    One member of the multi-start set.  This is v1's
    ``generate_dihedral_conformers`` generalized from 1 to ``d`` torsions,
    with v1's ring branch applied **per torsion instead of per molecule**
    (DESIGN.md 4.1 fallback 2): ``SetDihedralDeg`` is called for the acyclic
    driven torsions and skipped for the endocyclic ones, while
    ``MMFFAddTorsionConstraint`` is added for **all** ``d``.

    Ordering is a diagnostic, not a tuning parameter: a rotation about ``j-k``
    fixes ``j`` and ``k``, so every other dihedral is a rotation invariant and
    the benchmark measured the spread over all ``d!`` orders at ``<= 5.7e-14``
    deg (geometries agreeing to ``9.0e-8`` A RMSD).
    """

    def __init__(
        self,
        ctx: MoleculeContext,
        start: StartSpec,
        settings: Optional[ConformerSettings] = None,
        rotamers: Optional[Sequence[Sequence[int]]] = None,
        order: Optional[Sequence[int]] = None,
    ) -> None:
        self.ctx = ctx
        self.start = start
        self.settings = settings or ConformerSettings()
        self.rotamers = [tuple(int(i) for i in q) for q in (rotamers or ())]
        self.order = list(range(ctx.d)) if order is None else [int(k) for k in order]
        if sorted(self.order) != list(range(ctx.d)):
            raise ValueError(f"order must be a permutation of 0..{ctx.d - 1}")
        self.name = f"rdkit-sequential/{start.label}"

    # -- internals -------------------------------------------------------

    def _embed(self):
        """A fresh ETKDGv3 embedding, MMFF-cleaned, with the presets applied."""
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms

        mol = Chem.Mol(self.ctx.mol)
        mol.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = int(self.start.seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None, "gen_embed_failed"
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        conf = mol.GetConformer()
        for q, value in zip(self.rotamers, self.start.presets):
            try:
                rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(value))
            except Exception as exc:  # pragma: no cover - ring rotamer, skipped
                logger.debug("rotamer preset %s failed: %s", q, exc)
        return mol, ""

    def _restrained_mmff(self, mol, target: Sequence[float]) -> str:
        """MMFF94 with torsion constraints on all ``d``; '' on success."""
        from rdkit.Chem import rdForceFieldHelpers

        props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
        if props is None:
            return "gen_mmff_typing_failed"
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props)
        if ff is None:
            return "gen_mmff_setup_failed"
        for q, value in zip(self.ctx.dihedrals, target):
            ff.MMFFAddTorsionConstraint(
                int(q[0]), int(q[1]), int(q[2]), int(q[3]),
                False, float(value), float(value),
                float(self.settings.mmff_torsion_force),
            )
        mode = self.settings.resolved_position_constraints(self.ctx)
        if mode != "off":
            ring_atoms = self.ctx.ring_atoms
            driven_atoms = self.ctx.driven_atoms
            r_tol, r_force = RING_POSITION_CONSTRAINT
            v_tol, v_force = V1_POSITION_CONSTRAINT
            for atom in mol.GetAtoms():
                i = atom.GetIdx()
                if mode == "ring_relaxed":
                    # only ring atoms that are not part of a driven torsion:
                    # keeps the ring near its embedded pucker while leaving the
                    # driven torsion and everything acyclic free to relax
                    if i in ring_atoms and i not in driven_atoms:
                        ff.MMFFAddPositionConstraint(i, r_tol, r_force)
                else:  # "v1", verbatim
                    if i in ring_atoms:
                        ff.MMFFAddPositionConstraint(i, r_tol, r_force)
                    else:
                        ff.MMFFAddPositionConstraint(i, v_tol, v_force)
        rounds = int(self.settings.mmff_max_rounds)
        while ff.Minimize(maxIts=int(self.settings.mmff_max_iterations)) and rounds > 0:
            rounds -= 1
        return ""

    # -- API -------------------------------------------------------------

    def generate(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> GenerationResult:
        """Produce a geometry at ``target``.  ``hint`` is ignored by design."""
        from rdkit.Chem import rdMolTransforms

        t0 = time.time()
        res = GenerationResult(strategy="rdkit-sequential", start_label=self.start.label)
        tol = self.settings.resolved_tol_deg(self.ctx)
        tgt = [float(x) for x in wrap_deg(np.asarray(target, dtype=float))]
        if len(tgt) != self.ctx.d:
            raise ValueError(f"target has {len(tgt)} values, expected {self.ctx.d}")

        mol, reason = self._embed()
        if mol is None:
            res.reason = reason
            res.wall_time = time.time() - t0
            return res
        conf = mol.GetConformer()

        n_ring_skipped = 0
        for k in self.order:
            q = self.ctx.dihedrals[k]
            if self.ctx.ring_bond_flags[k]:
                # RDKit refuses a ring central bond ("bond (j,k) must not
                # belong to a ring"); MMFFAddTorsionConstraint does the work.
                n_ring_skipped += 1
                continue
            try:
                rdMolTransforms.SetDihedralDeg(
                    conf, *[int(i) for i in q], float(tgt[k])
                )
            except Exception as exc:
                res.reason = f"gen_set_dihedral_failed:{type(exc).__name__}"
                res.wall_time = time.time() - t0
                return res
        res.meta["n_ring_skipped"] = n_ring_skipped

        positions_set = np.asarray(conf.GetPositions(), dtype=float)
        res.angles_after_set = self.ctx.measure(positions_set)
        res.max_err_after_set = max_angle_error(res.angles_after_set, tgt)
        # The acyclic torsions must be *exact* here - SetDihedralDeg hits the
        # requested value to 5.7e-14 deg - so a miss means the call silently
        # did not take effect.  The endocyclic ones cannot be set at all and
        # are excluded from this check; MMFF has to pull them.
        acyclic = [k for k in range(self.ctx.d) if not self.ctx.ring_bond_flags[k]]
        if acyclic:
            err_set = max_angle_error(
                [res.angles_after_set[k] for k in acyclic],
                [tgt[k] for k in acyclic],
            )
            res.meta["max_err_after_set_acyclic"] = err_set
            if not (err_set <= _SET_DIHEDRAL_TOL_DEG):
                res.reason = f"gen_set_dihedral_not_applied:{err_set:.3g}deg"
                res.wall_time = time.time() - t0
                return res

        reason = self._restrained_mmff(mol, tgt)
        if reason:
            res.reason = reason
            res.wall_time = time.time() - t0
            return res

        positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        return verify_generated(self.ctx, res, positions, tgt, tol, t0)

    def geometry_at(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> np.ndarray:
        """:class:`parametrizani2.driver.GeometrySource` adapter."""
        res = self.generate(target, hint)
        if not res.ok:
            logger.warning("%s failed at %s: %s", self.name, tuple(target), res.reason)
            raise GeneratorFailure(res.reason, res)
        return res.positions


# ==========================================================================
# (b) warm start - an extra member, never a replacement
# ==========================================================================


class WarmStartGenerator:
    """Drive from an already-optimized neighbour to the target in small steps.

    Strategy (b) of DESIGN.md 4.  Used **only** as one member of the
    multi-start set (DESIGN.md 4.1 fallback 3): it is the one thing that
    reaches targets a fresh embed cannot (+48 percentage points of the ring
    grid) and the cheapest way to stay inside the reference optimizer's pull
    range at high ``d``, and it is *also* reproducibly 0.369 kcal/mol
    (acyclic) to 3.161 kcal/mol (ring) above the lowest branch, with
    ~0.000 kcal/mol hysteresis to hide it.

    ``mm_driver`` is an :class:`parametrizani2.mm.RestrainedMinimizer` built
    with ``zero_driven=False``: the driving must happen on the **full** GAFF
    surface, not on the flattened one ``E_MM`` is measured on.

    .. note::

       If an anchor pool is used instead of the driver's nearest-neighbour
       hint, that pool must itself have been built multi-start.  Rebuilding it
       multi-start moved butanol from 0.369 kcal/mol / 50% best-branch to
       0.211 / 75%, which is the direct confirmation that a warm start
       faithfully propagates whichever branch it was handed.
    """

    def __init__(
        self,
        ctx: MoleculeContext,
        mm_driver: TorsionDriverLike,
        settings: Optional[ConformerSettings] = None,
        anchors: Optional[Sequence[GeometryHintLike]] = None,
        neighbour_rank: int = 0,
    ) -> None:
        self.ctx = ctx
        self.mm_driver = mm_driver
        self.settings = settings or ConformerSettings()
        self.anchors = list(anchors or ())
        self.neighbour_rank = int(neighbour_rank)
        self.name = f"warm-start/{self.settings.twist_mode}"
        if self.settings.twist_mode not in ("mm", "rdkit"):
            raise ValueError(
                "twist_mode must be 'mm' or 'rdkit'; v1's maskless ASE "
                "set_dihedral ('ase_a4') moves only atom 4 and is a bug, not a "
                "supported mode"
            )

    # -- internals -------------------------------------------------------

    def _pick_anchor(
        self, target: Sequence[float], hint: Optional[GeometryHintLike]
    ) -> Optional[Tuple[np.ndarray, Tuple[float, ...], float]]:
        """``(positions, start angles measured on them, torus distance)``."""
        candidates: List[Any] = []
        if hint is not None and getattr(hint, "positions", None) is not None:
            candidates.append(hint)
        candidates.extend(a for a in self.anchors if getattr(a, "positions", None) is not None)
        if not candidates:
            return None
        scored = sorted(
            candidates,
            key=lambda a: periodic_distance(
                self.ctx.measure(np.asarray(a.positions, dtype=float)), target
            ),
        )
        anchor = scored[min(self.neighbour_rank, len(scored) - 1)]
        positions = np.asarray(anchor.positions, dtype=float)
        # measured, never the stored *requested* target: the achieved angles are
        # what the geometry actually has, and the step count depends on them
        start = self.ctx.measure(positions)
        return positions, start, periodic_distance(start, target)

    def _twist(self, positions: np.ndarray, angles: Sequence[float]) -> np.ndarray:
        """Rigidly rotate each acyclic driven torsion to ``angles``."""
        from rdkit import Chem
        from rdkit.Chem import rdMolTransforms

        mol = Chem.Mol(self.ctx.mol)
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, [float(x) for x in positions[i]])
        for k, q in enumerate(self.ctx.dihedrals):
            if self.ctx.ring_bond_flags[k]:
                continue  # cannot be set rigidly; the restraint handles it
            rdMolTransforms.SetDihedralDeg(
                conf, *[int(i) for i in q], float(angles[k])
            )
        return np.asarray(conf.GetPositions(), dtype=float)

    # -- API -------------------------------------------------------------

    def generate(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> GenerationResult:
        t0 = time.time()
        res = GenerationResult(strategy="warm-start", start_label=self.name)
        tol = self.settings.resolved_tol_deg(self.ctx)
        tgt = np.asarray(wrap_deg(np.asarray(target, dtype=float)), dtype=float)

        picked = self._pick_anchor(tgt, hint)
        if picked is None:
            res.reason = "gen_no_anchor"
            res.wall_time = time.time() - t0
            return res
        positions, start, distance = picked
        res.meta["anchor_distance_deg"] = distance
        if not np.all(np.isfinite(start)):
            res.reason = "gen_anchor_angle_undefined"
            res.wall_time = time.time() - t0
            return res

        delta = np.asarray(wrap_deg(tgt - np.asarray(start, dtype=float)), dtype=float)
        n_steps = int(
            max(1, math.ceil(float(np.max(np.abs(delta))) / self.settings.max_step_deg))
        )
        res.meta["n_twist_steps"] = n_steps
        try:
            if self.settings.twist_mode == "mm":
                positions, _angles, n_steps = self.mm_driver.drive(
                    positions,
                    start,
                    tgt,
                    max_step_deg=self.settings.max_step_deg,
                )
            else:
                for s in range(1, n_steps + 1):
                    inter = np.asarray(
                        wrap_deg(np.asarray(start, dtype=float) + delta * (s / n_steps)),
                        dtype=float,
                    )
                    positions = self._twist(positions, inter)
                    positions = self.mm_driver.relax_to(
                        positions, inter, final=(s == n_steps)
                    )
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            res.reason = f"gen_drive_failed:{type(exc).__name__}: {exc}"
            res.wall_time = time.time() - t0
            return res
        res.meta["n_twist_steps"] = int(n_steps)

        positions = np.asarray(positions, dtype=float)
        return verify_generated(
            self.ctx, res, positions, [float(x) for x in tgt], tol, t0
        )

    def geometry_at(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> np.ndarray:
        res = self.generate(target, hint)
        if not res.ok:
            logger.warning("%s failed at %s: %s", self.name, tuple(target), res.reason)
            raise GeneratorFailure(res.reason, res)
        return res.positions


# ==========================================================================
# (c) multi-start
# ==========================================================================


class MultiStartGenerator:
    """Run every member at the same target and keep the lowest reference energy.

    This is the project default.  The selection metric is the **reference**
    energy, which is why a ``scorer`` is required: picking by MMFF energy is
    cheaper but was not the policy the benchmark validated, and picking by
    "the first one that works" is single-start with extra steps.

    The scorer is normally
    :meth:`parametrizani2.reference.ReferenceOptimizer.score`.  That optimizer
    memoizes its results, so the reference optimization the selector spends on
    the winning start is **the same one** the driver then asks for: a complete
    multi-start point costs ``n_starts`` reference optimizations, not
    ``n_starts + 1``.

    ``meta['branch_gap']`` records second-best minus best at every point - the
    benchmark's decisive metric, free of charge, as a per-run diagnostic.  The
    driver's :class:`~parametrizani2.driver.GeometrySource` protocol returns
    only coordinates, so that diagnostic cannot travel on the ``SamplePoint``;
    it is logged per point and kept on :attr:`last_result` for callers that
    orchestrate the three stages themselves.
    """

    def __init__(
        self,
        ctx: MoleculeContext,
        members: Sequence[GeometrySourceLike],
        settings: Optional[ConformerSettings] = None,
        scorer: Optional[Callable[[Sequence[float], np.ndarray], Optional[float]]] = None,
        name: str = "multi-start",
    ) -> None:
        if not members:
            raise ValueError("MultiStartGenerator needs at least one member")
        self.ctx = ctx
        self.members = list(members)
        self.settings = settings or ConformerSettings()
        self.scorer = scorer
        self.name = name
        #: the most recent :class:`GenerationResult`, including every candidate
        #: and the branch gap; the driver protocol cannot carry it
        self.last_result: Optional[GenerationResult] = None
        if self.settings.selection not in ("e_ref", "mmff"):
            raise ValueError(
                f"selection must be 'e_ref' or 'mmff', got {self.settings.selection!r}"
            )
        if self.settings.selection == "e_ref" and scorer is None:
            raise ValueError(
                "selection='e_ref' (the decided default, DESIGN.md 4.1) needs a "
                "scorer: pass reference.ReferenceOptimizer(...).score, or set "
                "ConformerSettings(selection='mmff') to accept the cheaper and "
                "un-validated MMFF selection"
            )
        if self.settings.selection == "mmff":
            logger.warning(
                "multi-start selection='mmff': the benchmark's 0.001 kcal/mol "
                "branch gap was measured selecting on the reference energy, not "
                "on MMFF; this is a cost-saving approximation"
            )

    # -- internals -------------------------------------------------------

    def score_candidate(
        self, target: Sequence[float], positions: np.ndarray
    ) -> Optional[float]:
        """The selection metric of one candidate start, or ``None`` if unusable."""
        if self.settings.selection == "mmff":
            return _mmff_energy(self.ctx, positions)
        value = self.scorer(target, positions)  # type: ignore[misc]
        return None if value is None else float(value)

    # -- API -------------------------------------------------------------

    def generate(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> GenerationResult:
        t0 = time.time()
        out = GenerationResult(strategy=self.name)
        candidates: List[GenerationResult] = []
        for member in self.members:
            res = member.generate(target, hint)
            if res.ok:
                score = self.score_candidate(target, res.positions)
                if score is None or not math.isfinite(score):
                    res.ok = False
                    res.reason = res.reason or "select_score_unavailable"
                else:
                    res.score = float(score)
            candidates.append(res)

        out.candidates = candidates
        scored = [c for c in candidates if c.ok and c.score is not None]
        out.meta["n_members"] = len(candidates)
        out.meta["n_usable"] = len(scored)
        out.meta["member_reasons"] = [c.reason for c in candidates]
        if not scored:
            reasons = [c.reason for c in candidates if c.reason]
            out.reason = "gen_all_starts_failed:" + ",".join(
                sorted(set(reasons)) or ["unknown"]
            )
            out.wall_time = time.time() - t0
            logger.warning(
                "multi-start: every start failed at %s (%s)",
                tuple(float(x) for x in target),
                out.reason,
            )
            self.last_result = out
            return out

        scored.sort(key=lambda c: c.score)
        best = scored[0]
        if len(scored) > 1:
            out.meta["branch_gap"] = float(scored[1].score - best.score)
            out.meta["branch_spread"] = float(scored[-1].score - best.score)
        if self.settings.energy_cap is not None:
            # Recorded, not applied here: a cap is only meaningful against the
            # global minimum of the surface, which one point does not know.
            # FitSettings.energy_cap applies it where every point is visible.
            out.meta["energy_cap"] = float(self.settings.energy_cap)
        out.ok = True
        out.positions = best.positions
        out.angles = best.angles
        out.max_err = best.max_err
        out.angles_after_set = best.angles_after_set
        out.max_err_after_set = best.max_err_after_set
        out.score = best.score
        out.start_label = best.start_label
        out.meta["selected"] = best.start_label
        out.meta["selected_strategy"] = best.strategy
        out.meta["scores"] = [c.score for c in scored]
        out.wall_time = time.time() - t0
        self.last_result = out
        logger.info(
            "multi-start at %s: %d/%d usable, kept %s, branch gap %s kcal/mol",
            tuple(round(float(x), 1) for x in target),
            len(scored),
            len(candidates),
            best.start_label,
            "n/a"
            if "branch_gap" not in out.meta
            else f"{out.meta['branch_gap']:.3f}",
        )
        return out

    def geometry_at(
        self, target: Sequence[float], hint: Optional[GeometryHintLike] = None
    ) -> np.ndarray:
        res = self.generate(target, hint)
        if not res.ok:
            logger.warning("%s failed at %s: %s", self.name, tuple(target), res.reason)
            raise GeneratorFailure(res.reason, res)
        return res.positions


def _mmff_energy(ctx: MoleculeContext, positions: np.ndarray) -> Optional[float]:
    """Unrestrained MMFF94 energy of ``positions`` (kcal/mol), for selection."""
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers

    mol = Chem.Mol(ctx.mol)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, [float(x) for x in positions[i]])
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    if props is None:
        return None
    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props)
    if ff is None:
        return None
    return float(ff.CalcEnergy())


# ==========================================================================
# the factory
# ==========================================================================


def make_generator(
    ctx: MoleculeContext,
    *,
    settings: Optional[ConformerSettings] = None,
    scorer: Optional[Callable[[Sequence[float], np.ndarray], Optional[float]]] = None,
    mm_driver: Optional[TorsionDriverLike] = None,
    anchors: Optional[Sequence[GeometryHintLike]] = None,
    n_starts: Optional[Any] = None,
) -> MultiStartGenerator:
    """Assemble the decided default generator.

    ``n_starts = 4`` RDKit sequential members with a fresh ETKDG seed *and* a
    preset of every non-driven rotamer, plus - when ``include_warm_start``
    applies - one warm-start member appended to that set.

    Parameters
    ----------
    scorer
        Lowest-``E_ref`` selection callable; required unless
        ``settings.selection == "mmff"``.
    mm_driver
        :class:`parametrizani2.mm.RestrainedMinimizer` with
        ``zero_driven=False``, required when a warm-start member is included.
    n_starts
        Overrides ``settings.n_starts``.  Pass ``"auto"`` to use
        :func:`recommended_n_starts` on the discovered non-driven rotamer
        count (an extrapolation - read its warning).

    Raises
    ------
    RingPolicyError
        For the refused ring cases, before any compute is spent.
    """
    settings = settings or ConformerSettings()
    rotamers = nondriven_rotamer_torsions(ctx)
    want_warm = settings.resolved_include_warm_start(ctx)

    if settings.enforce_ring_policy:
        policy = check_ring_policy(
            ctx,
            has_warm_start=bool(want_warm and mm_driver is not None),
            energy_cap=settings.energy_cap,
        )
    else:
        policy = RingPolicy()

    requested = settings.n_starts if n_starts is None else n_starts
    if requested == "auto":
        n = recommended_n_starts(len(rotamers))
    else:
        n = int(requested)
    if n != settings.n_starts:
        logger.info(
            "n_starts=%d (%d non-driven rotamer(s): %s)",
            n,
            len(rotamers),
            [tuple(q) for q in rotamers],
        )

    starts = build_starts(n, len(rotamers), base_seed=settings.base_seed)
    members: List[GeometrySourceLike] = [
        RDKitSequentialGenerator(ctx, s, settings, rotamers=rotamers) for s in starts
    ]
    if want_warm:
        if mm_driver is None:
            raise ValueError(
                "include_warm_start requires mm_driver "
                "(mm.RestrainedMinimizer(..., zero_driven=False))"
            )
        members.append(
            WarmStartGenerator(ctx, mm_driver, settings, anchors=anchors)
        )
    gen = MultiStartGenerator(ctx, members, settings, scorer=scorer)
    gen.name = "multi-start(%d rdkit%s)" % (n, "+warm" if want_warm else "")
    logger.info(
        "generator: %s, tol %.3g deg, position constraints %r%s",
        gen.name,
        settings.resolved_tol_deg(ctx),
        settings.resolved_position_constraints(ctx),
        ", ring policy: %s" % (policy.endocyclic,) if policy.is_ring_case else "",
    )
    return gen


# ==========================================================================
# the CLI stage factory (docs/api/cli.md, "what the CLI expects of the
# chemistry stages")
# ==========================================================================


def context_from_prep(
    prep: Any = None,
    *,
    specs: Optional[Sequence[DihedralSpec]] = None,
    dihedrals: Optional[Sequence[Sequence[int]]] = None,
    labels: Sequence[str] = (),
    topology: Any = None,
) -> MoleculeContext:
    """A :class:`MoleculeContext` in the atom order of ``prep``'s topology.

    ``topology.prepare_molecule`` embeds a SMILES input once into
    ``<work_dir>/input_from_smiles.sdf`` and hands *that* file to
    ``antechamber``, so the SDF's atom order **is** the mol2's and the
    prmtop's.  Reading it back is therefore the only construction that is
    guaranteed to address the same atoms as the stored index quartets; an
    independent re-embedding of the same SMILES is not, and
    :class:`~parametrizani2.mm.RestrainedMinimizer` would reject it.

    Raises
    ------
    ValueError
        When no structure file with bond orders is available, naming what is
        needed.  A tleap PDB is deliberately not accepted: it carries no bond
        orders, so the rotamer discovery and the stereo checks would run on a
        proximity-guessed molecule.
    """
    from rdkit import Chem

    quartets = (
        [tuple(int(i) for i in s.indices) for s in specs]
        if specs is not None
        else [tuple(int(i) for i in q) for q in (dihedrals or ())]
    )
    if not quartets:
        raise ValueError("context_from_prep needs `specs` or `dihedrals`")
    names = [str(x) for x in labels]
    if specs is not None and not names:
        names = [s.name or f"t{i}" for i, s in enumerate(specs)]

    path = getattr(prep, "structure_file", None)
    source = getattr(prep, "source", None)
    #: extensions that mean "this string is a file, not a SMILES"
    structure_ext = (".sdf", ".mol", ".mol2", ".pdb", ".ac", ".prepi", ".prepc")
    mol = None
    if path and os.path.splitext(str(path))[1].lower() in (".sdf", ".mol"):
        mol = Chem.MolFromMolFile(str(path), removeHs=False)
    elif path and os.path.splitext(str(path))[1].lower() == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False)
    looks_like_smiles = bool(
        source
        and not os.path.exists(str(source))
        and os.path.splitext(str(source))[1].lower() not in structure_ext
    )
    if mol is None and looks_like_smiles:
        # a SMILES source whose embedded SDF is gone: re-embedding is only
        # safe because prepare_molecule used the same AddHs order and seed
        logger.warning(
            "no structure file from prepare_molecule; re-embedding the SMILES "
            "with the same seed. The atom order is cross-checked by mm.py."
        )
        return MoleculeContext.from_smiles(
            str(source), quartets, names, random_seed=0xF00D
        )
    if mol is None:
        raise ValueError(
            "could not build a MoleculeContext for the conformer stage: "
            f"prep.structure_file={path!r} is not an SDF/mol/mol2 file with "
            "bond orders. Pass --sdf (or --smiles) rather than --pdb, or build "
            "the MoleculeContext yourself and use the Python API "
            "(docs/quickstart.md section 7)."
        )
    n_topo = getattr(topology, "n_atoms", None)
    if n_topo is not None and int(n_topo) != mol.GetNumAtoms():
        raise ValueError(
            f"the structure file has {mol.GetNumAtoms()} atoms and the typed "
            f"mol2 {int(n_topo)}; they must be the same molecule in the same "
            "order"
        )
    return MoleculeContext.from_rdkit(mol, quartets, names)


def make_geometry_source(
    *,
    prep: Any = None,
    specs: Optional[Sequence[DihedralSpec]] = None,
    dihedrals: Optional[Sequence[Sequence[int]]] = None,
    topology: Any = None,
    inventory: Any = None,
    n_starts: Any = DEFAULT_N_STARTS,
    strategy: str = "multistart",
    warm_step_deg: float = DEFAULT_MAX_STEP_DEG,
    prmtop: Optional[str] = None,
    model: str = "ani2x",
    device: str = "cpu",
    fmax: float = 0.01,
    steps: int = 500,
    **_unused: Any,
) -> Any:
    """The ``conformers`` stage factory the CLI discovers (DESIGN 4.1).

    ``strategy`` is the CLI's ``--conformer-strategy``:

    * ``"multistart"`` (default) -- ``n_starts`` RDKit sequential members,
      each a fresh ETKDG embed plus a preset of every non-driven rotamer,
      selected on the **lowest reference energy**.  This is the decided
      default and the policy the shipped ground-truth grids were rebuilt
      with.
    * ``"single"`` -- one start.  Measured 0.28-0.33 kcal/mol off the best
      branch; kept because the CLI offers it.
    * ``"warm"`` -- warm start alone, which the benchmark calls a trap.  Needs
      ``prmtop`` for the full-surface ``mm.RestrainedMinimizer`` that drives
      it.

    The ``e_ref`` selector needs a reference optimizer, and the CLI builds
    this stage *before* the reference stage and never introduces them.  So the
    scorer comes from :func:`parametrizani2.reference.shared_reference_optimizer`,
    which both factories call with the same arguments and which returns the
    **same object** inside one worker process: the winner's optimization is
    then served from that optimizer's memo instead of being recomputed, and a
    point costs ``n_starts`` reference optimizations rather than
    ``n_starts + 1``.
    """
    ctx = context_from_prep(
        prep, specs=specs, dihedrals=dihedrals, topology=topology
    )
    instances = (
        tuple(tuple(int(i) for i in ins.indices) for ins in inventory.instances)
        if inventory is not None
        else ()
    )
    settings = ConformerSettings(
        n_starts=DEFAULT_N_STARTS if n_starts is None else n_starts,
        selection="e_ref",
        max_step_deg=float(warm_step_deg),
    )

    from .reference import shared_reference_optimizer

    refopt = shared_reference_optimizer(
        ctx,
        instances=instances,
        model=model,
        device=device,
        fmax=fmax,
        steps=steps,
        n_starts=settings.n_starts,
    )

    mm_driver = None
    want_warm = str(strategy) == "warm" or settings.resolved_include_warm_start(ctx)
    if want_warm:
        if not prmtop:
            raise ValueError(
                f"conformer strategy {strategy!r} (or an endocyclic driven "
                "torsion) needs a warm-start driver, which needs the prmtop; "
                "none was given"
            )
        from .mm import MMSettings, RestrainedMinimizer

        mm_driver = RestrainedMinimizer(
            prmtop,
            inventory=inventory,
            ctx=ctx,
            zero_driven=False,
            settings=MMSettings(),
        )

    if str(strategy) == "warm":
        gen = WarmStartGenerator(ctx, mm_driver, settings)
        gen.name = "warm-start"
        return gen
    if str(strategy) == "single":
        settings.n_starts = 1
    elif str(strategy) != "multistart":
        raise ValueError(
            f"conformer strategy must be multistart|single|warm, got {strategy!r}"
        )
    return make_generator(
        ctx, settings=settings, scorer=refopt.score, mm_driver=mm_driver
    )
