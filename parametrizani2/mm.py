"""
``d``-dimensional restrained MM minimization with the fitted torsions zeroed.

This generalizes ParametrizANI v1's ``EnergyMinimizer.minimize_scan`` from one
restrained torsion to ``d``, and - more importantly - fixes *what* gets zeroed.

``E_MM`` is the surface the fitted torsion series corrects, so it must be the
force field **with the fitted torsions removed**.  Everything below follows
from that.

The zeroing invariant (DESIGN.md 6.1) - the point of this module
----------------------------------------------------------------

Zeroing is unavoidably at the level of atom **types**, not atom indices.
Zeroing a fitted central bond removes GAFF torsion energy from *every* instance
of *every* quartet on that type pair: for 1-butanol at ``d = 2`` that is **25
of the molecule's 30 torsions**.  The fit is only correct if the set zeroed
here is **exactly** the set ``topology.update_frcmod`` zeroes in the frcmod.
If the two differ, ``E_MM`` is missing energy the force field still contains
(or vice versa) and the fitted series silently absorbs the difference - with no
diagnostic anywhere, because the training RMSE is unaffected.

So:

* the default ``zeroing = "atom_types"`` zeroes every ``PeriodicTorsionForce``
  term whose **central bond's atom-type pair** matches a fitted one;
* the set actually zeroed is exposed as
  :attr:`RestrainedMinimizer.zeroed_quartet_keys` so Phase 3 can assert set
  equality from the outside;
* and it is asserted **at build time** against
  :meth:`parametrizani2.topology.TorsionInventory.zero_targets`, which is the
  same function the frcmod writer consumes.  A mismatch raises
  :class:`ZeroingMismatchError`.

``zeroing = "atom_indices"`` reproduces v1's and the Phase 1 benchmark's
narrower behaviour (only torsions sharing the driven central bond *by index*).
It is kept for comparison and **cannot** satisfy the invariant on a molecule
with several instances of a fitted type pair; it logs that it cannot.

The related v1 bug that makes the risk concrete: v1's
``_contains_central_pattern`` matches the **outer** bond as well as the central
one, so fitting 1-butanol's ``C-C-O-H`` also zeroed ``c3-c3-c3-oh`` - whose
central bond is ``c3-c3`` - in the frcmod, while ``minimize_scan`` never
removed it from ``E_MM``.  ``topology.py`` matches the central bond only, and
so does this module.

Two deliberate deviations from v1, both of which change the fitted numbers
-------------------------------------------------------------------------

1. **The restraint energy is removed from ``E_MM``.**  v1 reports the total
   potential energy, restraint penalty included.  With ``d`` restraints and
   more strain in ``n`` dimensions that contaminates ``E_MM``.  The restraint
   force gets its own force group, its energy is subtracted, and the penalty is
   kept as a diagnostic (a large penalty means the point was not really
   reached, and is flagged).
2. **``constraints = None``** instead of v1's ``HBonds``, so the MM energy is
   evaluated on the same unconstrained X-H surface as the reference.

Angles, and why a 1 deg tolerance would be wrong
------------------------------------------------

With ``k = 1000`` kJ/mol the restrained minimum sits a few degrees off target
*by construction*: the restraint torque ``k*sin(dtheta)`` balances a GAFF
torsion gradient of ~20 kJ/mol/rad at ``dtheta`` of about 1 deg.  Measured:
median 0.17-0.36 deg on the acyclic systems (p95 1.7-3.2) and **1.1-2.2 deg
median, 4.2-4.7 deg p95 on the ring system**.  Rejecting on 1 deg would discard
physically correct points.  This is exactly why ``angle_source = "mm"`` is the
default (DESIGN.md 3.4): the achieved angles are reported - for the driven
torsions **and for every torsion instance** - and the fit uses them.
:data:`DEFAULT_ANGLE_TOL_DEG` is a "the point slid to a different node"
tripwire, not an accuracy criterion.

Relaxation mode
---------------

``mm_mode = "relaxed"`` (the default, DESIGN.md 11.1, decided 2026-11-23)
relaxes the MM side independently from the same starting geometry as the
reference side.  It keeps continuity with v1 and gives ``E_MM`` at a true MM
minimum.  ``mm_mode = "single_point_at_reference"`` implements option (ii) - a
single point at the reference-relaxed geometry - which removes the two-geometry
inconsistency but leaves ``E_MM`` off an MM minimum, so the fit absorbs MM
strain.  It is **not** the default.

Which minimum
-------------

A relaxed ``E_MM`` is meant to be the **lowest** restrained MM minimum at the
point's target angles.  A local minimiser returns the minimum of the basin its
start is in, and on the zeroed-torsion MM surface a coordinate nothing drives
(a hydroxyl or methyl rotor, a second torsion about the same bond) can have
several.  Until 2026-12-09 the MM side was minimised from **one** start, the
geometry the multi-start generator chose for its *reference* energy, so where
that start sat in a higher MM basin the point kept it.  The other generator
candidates and the reference-relaxed geometry were computed and discarded.

On the ground-truth grids this was measured and fixed by neighbour-seeded
multi-start (``benchmarks/ground_truth/branch_consistent_emm.py``,
``reports/data/branch_consistent_emm.json``): 254 of 576 1-butanol nodes
(median 0.15, max 1.00 kcal/mol) and 1398 of 5832 ccssco nodes (median 3.21,
max 5.00) were above the lowest minimum, and ccssco's ``E_MM``
mirror-symmetry violation was 0.543 kcal/mol RMS, 0.002 after the fix.

``mm_starts = "all_available"`` is the same remedy in production: every
start the driver has -- the generator's chosen one, the reference-relaxed
geometry, and every other usable generator candidate -- is minimised with
the same restraint, and the lowest restrained objective that passes every
check is kept (ties go to the generator's start).  Each start is a full
minimisation, so the MM side costs up to ``n_starts + 1`` times as much; the
reference side, which dominates a point's cost, is untouched.  It is opt-in:
``mm_starts = "single"`` stays the default, and the measurement behind that
choice is ``benchmarks/validation/mm_starts_production.py`` ->
``reports/data/mm_starts_production.json``.  ``"all_available"`` does not
search for minima the starts do not reach: it is the best of the starts the
point already has, not a global optimum.

The starts come from the caller, not from the minimiser: ``run`` and
``minimize`` take ``extra_starts`` and only ``driver.PointComputer`` supplies
them.  A second minimiser built from the same settings -- the CLI's
default-GAFF2 twin (``cli._gaff2_twin``, ``zero_driven=False``) -- is
therefore only as branch-consistent as the starts its caller passes.  Since
2026-12-09 the CLI passes the same ones: under ``"all_available"`` it wraps
the ``E_MM`` engine in ``cli._MMWithGaff2Twin``, which runs the twin from
exactly the starts ``E_MM`` was minimised from, in the same call
(``cli.GAFF2_PROTOCOL_ALL_STARTS``), so ``E_GAFF2`` gets the same branch
selection as ``E_MM`` and the improvement over GAFF2 is not biased upward.
Under the default ``"single"`` the engine is not wrapped and the twin is one
minimisation from the point's ``geom_mm`` (``cli.GAFF2_PROTOCOL``), the same
single start ``E_MM`` used.  Any other caller that builds a twin and hands it
one start gets the old, biased behaviour.  The result's
``meta["n_starts_tried"]`` says how many starts were used.

Known, unresolved: **the MM side has its own hysteresis and it is larger than
the reference side's.**  At ``d = 3`` warm start showed ``E_ref`` hysteresis
0.001 kcal/mol and ``E_MM`` hysteresis **2.70 at p95**, giving 1.06 kcal/mol in
``delta``.  Reference-degenerate geometries relax to different minima on the
*zeroed-torsion* MM surface, which has less structure to hold them.  That is
the branch inconsistency of "Which minimum" seen from a warm start; the grids'
ccssco instance of it was removed by the 2026-12-09 fix.  In production the
default ``mm_starts = "single"`` still has it.

Guards
------

The same finite-value guards as ``reference.py``: non-finite coordinates,
angles or energies fail the point loudly.  ``nan > tol`` is ``False``, so an
unchecked NaN reads as success.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .conformers import (
    MoleculeContext,
    compare_structures,
    fingerprint,
    max_angle_error,
    measure_quartets,
)
from .topology import TorsionInventory, canonical_bond_key, canonical_quartet_key
from .types import wrap_deg

logger = logging.getLogger(__name__)

__all__ = [
    "KJ_PER_KCAL",
    "DEFAULT_FORCE_CONSTANT_KJ",
    "DEFAULT_TOLERANCE_KJ_NM",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_ANGLE_TOL_DEG",
    "DEFAULT_PENALTY_WARN_KCAL",
    "MM_STARTS_CHOICES",
    "DEFAULT_MM_STARTS",
    "RESTRAINT_FORCE_GROUP",
    "RESTRAINT_EXPRESSION",
    "MMError",
    "ZeroingMismatchError",
    "MMConfigurationError",
    "MMSettings",
    "MMResult",
    "ZeroingReport",
    "read_prmtop_atom_types",
    "RestrainedMinimizer",
    # the CLI stage factory (docs/api/cli.md)
    "make_mm_engine",
]


# ==========================================================================
# documented scientific defaults
# ==========================================================================

KJ_PER_KCAL = 4.184

#: Restraint force constant, kJ/mol (DESIGN.md 6).
DEFAULT_FORCE_CONSTANT_KJ = 1000.0

#: ``minimizeEnergy`` tolerance, kJ/mol/nm (DESIGN.md 6).
DEFAULT_TOLERANCE_KJ_NM = 0.001

#: ``minimizeEnergy`` iteration cap.  ``0`` is OpenMM's "iterate until the
#: tolerance is met", which is what the restrained minimum requires.
DEFAULT_MAX_ITERATIONS = 0

#: How far the restrained minimum may sit from the requested angle before the
#: point counts as a *different* point, degrees.  Ten degrees is half of the
#: coarsest grid step used in the project.  Read the module docstring before
#: lowering it: the measured misses are 0.17-0.36 deg median on acyclic
#: systems and 1.1-2.2 deg median / 4.7 deg p95 on rings, all of them correct.
DEFAULT_ANGLE_TOL_DEG = 10.0

#: Restraint penalty above which the point is flagged in ``meta``, kcal/mol.
DEFAULT_PENALTY_WARN_KCAL = 0.5

#: Which starting geometries the ``"relaxed"`` MM side is minimised from
#: (:attr:`MMSettings.mm_starts`; see "Which minimum" in the module docstring).
#: ``"single"`` is the generator's chosen start only, the behaviour before
#: 2026-12-09; ``"all_available"`` adds the reference-relaxed geometry and
#: every other usable generator candidate and keeps the lowest restrained
#: minimum.
MM_STARTS_CHOICES = ("single", "all_available")
DEFAULT_MM_STARTS = "single"

#: Force group the restraint lives in, so its energy can be read alone.
RESTRAINT_FORCE_GROUP = 31

#: The restraint, flat-bottomed in neither sense: periodic, smooth, and
#: **stationary at 180 deg from the target** - which is why a point that misses
#: by more than 90 deg is simply lost rather than pulled back (DESIGN.md 11.3).
RESTRAINT_EXPRESSION = "k*(1-cos(theta-theta0))"


# ==========================================================================
# errors
# ==========================================================================


class MMError(Exception):
    """Base class for MM-side errors."""


class ZeroingMismatchError(MMError):
    """What this module zeroes is not what the frcmod will zero.

    DESIGN.md 6.1: the single most important invariant between the MM side and
    the export side.  Raised at build time, before any energy is computed,
    because every number produced afterwards would be wrong by an amount no
    training RMSE reveals.
    """


class MMConfigurationError(MMError):
    """The minimizer was asked for something its configuration cannot deliver."""


# ==========================================================================
# prmtop atom types
# ==========================================================================

_FLAG_RE = re.compile(r"^%FLAG\s+(\S+)")
_FORMAT_RE = re.compile(r"^%FORMAT\((\d+)a(\d+)\)", re.IGNORECASE)


def read_prmtop_atom_types(path: str) -> List[str]:
    """The ``AMBER_ATOM_TYPE`` section of a prmtop, in prmtop atom order.

    Parsed directly (stdlib only) because ``openmm.app.AmberPrmtopFile``
    exposes the topology but not the atom types, and the types are what the
    type-level zeroing is keyed on.
    """
    types: List[str] = []
    width = 4
    in_section = False
    with open(path) as fh:
        for line in fh:
            flag = _FLAG_RE.match(line)
            if flag:
                in_section = flag.group(1) == "AMBER_ATOM_TYPE"
                continue
            if not in_section:
                continue
            fmt = _FORMAT_RE.match(line)
            if fmt:
                width = int(fmt.group(2))
                continue
            if line.startswith("%"):
                continue
            stripped = line.rstrip("\n")
            for start in range(0, len(stripped), width):
                token = stripped[start : start + width].strip()
                if token:
                    types.append(token)
    if not types:
        raise MMError(f"no AMBER_ATOM_TYPE section in {path!r}")
    return types


# ==========================================================================
# settings and results
# ==========================================================================


@dataclass
class MMSettings:
    """Every scientific knob of the MM side, explicit and recorded.

    Attributes
    ----------
    force_constant_kj, tolerance_kj_nm, max_iterations
        The restrained minimization, DESIGN.md 6.
    mm_mode
        ``"relaxed"`` (default, DESIGN.md 11.1) or
        ``"single_point_at_reference"``; see the module docstring.
    mm_starts
        ``"single"`` or ``"all_available"`` (:data:`MM_STARTS_CHOICES`):
        which starting geometries a ``"relaxed"`` point is minimised from.
        ``"all_available"`` minimises from the generator's chosen start, the
        reference-relaxed geometry and every other usable generator
        candidate, and keeps the **lowest restrained objective** (``E_MM``
        plus the restraint penalty, the function the minimiser minimises)
        among the starts that pass every check.  The driver supplies the
        extra starts (:attr:`RestrainedMinimizer.accepts_extra_starts`).
        Ignored by ``"single_point_at_reference"``, which minimises nothing.
        See "Which minimum" in the module docstring.
    zeroing
        ``"atom_types"`` (default, satisfies the DESIGN.md 6.1 invariant) or
        ``"atom_indices"`` (v1 / Phase 1 benchmark behaviour, for comparison).
    on_zeroing_mismatch
        ``"raise"`` (default) or ``"warn"``.  ``"warn"`` exists only so that a
        diagnostic run can proceed; a fit built on a warned run is wrong.
    angle_tol_deg
        See :data:`DEFAULT_ANGLE_TOL_DEG` - and the module docstring, which
        explains why this is not 1 deg.
    penalty_warn_kcal
        Restraint penalty above which ``meta['penalty_flagged']`` is set.
    check_structure
        Compare the minimized geometry against the geometry it started from
        (every 4-coordinate atom: umbrella inversion) and against the template
        at genuine stereocentres (stereo flip).  Needs a
        :class:`~parametrizani2.conformers.MoleculeContext`.
    platform, cpu_threads
        ``"CPU"`` with one thread: these systems are 15-25 atoms and the driver
        parallelizes over points, so more threads only thrash.
    """

    force_constant_kj: float = DEFAULT_FORCE_CONSTANT_KJ
    tolerance_kj_nm: float = DEFAULT_TOLERANCE_KJ_NM
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    restraint_group: int = RESTRAINT_FORCE_GROUP
    mm_mode: str = "relaxed"
    mm_starts: str = DEFAULT_MM_STARTS
    zeroing: str = "atom_types"
    on_zeroing_mismatch: str = "raise"
    angle_tol_deg: float = DEFAULT_ANGLE_TOL_DEG
    penalty_warn_kcal: float = DEFAULT_PENALTY_WARN_KCAL
    check_structure: bool = True
    platform: Optional[str] = "CPU"
    cpu_threads: int = 1
    #: loose tolerance (kJ/mol/nm) and iteration cap for the *intermediate*
    #: steps of a warm-start drive: they only have to follow the restraint
    drive_tolerance_kj_nm: float = 0.5
    drive_max_iterations: int = 500

    def __post_init__(self) -> None:
        if self.mm_mode not in ("relaxed", "single_point_at_reference"):
            raise ValueError(
                "mm_mode must be 'relaxed' or 'single_point_at_reference', got "
                f"{self.mm_mode!r}"
            )
        if self.mm_starts not in MM_STARTS_CHOICES:
            raise ValueError(
                f"mm_starts must be one of {MM_STARTS_CHOICES}, got "
                f"{self.mm_starts!r}"
            )
        if self.zeroing not in ("atom_types", "atom_indices"):
            raise ValueError(
                f"zeroing must be 'atom_types' or 'atom_indices', got {self.zeroing!r}"
            )
        if self.on_zeroing_mismatch not in ("raise", "warn"):
            raise ValueError(
                "on_zeroing_mismatch must be 'raise' or 'warn', got "
                f"{self.on_zeroing_mismatch!r}"
            )


@dataclass
class ZeroingReport:
    """Exactly what was zeroed, and how it compares with the frcmod's set.

    Phase 3 asserts ``set(zeroed_quartet_keys) == set(expected_quartet_keys)``
    from the outside; this module already asserts it at build time.
    """

    #: quartet keys whose ``PeriodicTorsionForce`` terms were set to ``k = 0``
    zeroed_quartet_keys: Tuple[str, ...] = ()
    #: ``topology.TorsionInventory.zero_targets(driven_keys)``
    expected_quartet_keys: Tuple[str, ...] = ()
    #: every proper-torsion quartet key the prmtop actually carries a term for
    present_quartet_keys: Tuple[str, ...] = ()
    #: expected but with no term in this force field - nothing to zero, and
    #: harmless, but reported rather than hidden
    missing_from_force_field: Tuple[str, ...] = ()
    #: central-bond type keys of the fitted torsions
    driven_bond_keys: Tuple[str, ...] = ()
    driven_quartet_keys: Tuple[str, ...] = ()
    n_zeroed_terms: int = 0
    #: how many proper terms *should* have been zeroed, i.e. how many carry a
    #: quartet key in ``expected_quartet_keys``.  Comparing key *sets* is not
    #: enough: v1's index-level zeroing can hit the same set of keys while
    #: leaving other instances of those keys alive (see
    #: :class:`ZeroingMismatchError`), so the invariant is stated per term.
    n_terms_on_zero_targets: int = 0
    n_torsion_terms: int = 0
    n_improper_terms: int = 0
    #: True when the comparison could be made at all (an inventory was given)
    checked: bool = False

    def describe(self) -> str:
        return (
            f"zeroed {self.n_zeroed_terms} of {self.n_torsion_terms} proper "
            f"torsion terms ({len(self.zeroed_quartet_keys)} quartet(s) on "
            f"{len(self.driven_bond_keys)} fitted central type bond(s)); "
            f"invariant {'checked' if self.checked else 'NOT checked'}"
        )


@dataclass
class MMResult:
    """Everything one restrained MM minimization produced."""

    ok: bool = False
    reason: str = ""
    #: kcal/mol, restraint penalty **removed**
    e_mm: float = float("nan")
    #: kcal/mol, what v1 would have reported
    e_total: float = float("nan")
    #: kcal/mol, the restraint penalty, kept as a diagnostic
    e_restraint: float = float("nan")
    positions: Optional[np.ndarray] = None
    angles: Tuple[float, ...] = ()
    angles_instances: Dict[int, float] = field(default_factory=dict)
    max_err: float = float("nan")
    mode: str = "relaxed"
    wall_time: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


# ==========================================================================
# the minimizer
# ==========================================================================


class RestrainedMinimizer:
    """OpenMM restrained minimization with the fitted torsions zeroed.

    Parameters
    ----------
    prmtop_path
        AMBER prmtop whose atom order matches the molecule's index order.  The
        order is cross-checked against every other source available
        (``inventory.topology.atom_types``, ``ctx``'s atomic numbers) and a
        mismatch raises: a silently reordered topology makes every index
        quartet address the wrong atoms.
    inventory
        :class:`~parametrizani2.topology.TorsionInventory`.  Supplies the
        fitted quartets, the torsion instances whose angles the ``shared``
        design matrix needs, the atom types, **and**
        :meth:`~parametrizani2.topology.TorsionInventory.zero_targets`, which
        is what makes the DESIGN.md 6.1 invariant checkable.  Strongly
        recommended; without it the invariant cannot be verified and that is
        logged as a warning.
    ctx
        :class:`~parametrizani2.conformers.MoleculeContext`, for the driven
        quartets and the structural checks.
    dihedrals, instances, atom_types
        Explicit alternatives to the two objects above.
    zero_driven
        ``True`` (default) builds the ``E_MM`` system.  ``False`` leaves GAFF
        intact and is what the warm-start *driver* needs: driving has to happen
        on the full surface, not on the flattened one.
    reference
        A :class:`~parametrizani2.reference.ReferenceOptimizer`, required only
        for ``mm_mode = "single_point_at_reference"``, which reads the
        reference-relaxed geometry out of its memo.
    """

    def __init__(
        self,
        prmtop_path: str,
        *,
        inventory: Optional[TorsionInventory] = None,
        ctx: Optional[MoleculeContext] = None,
        dihedrals: Optional[Sequence[Sequence[int]]] = None,
        instances: Optional[Sequence[Sequence[int]]] = None,
        atom_types: Optional[Sequence[str]] = None,
        settings: Optional[MMSettings] = None,
        zero_driven: bool = True,
        reference: Any = None,
        **overrides: Any,
    ) -> None:
        self.prmtop_path = os.path.abspath(str(prmtop_path))
        if not os.path.isfile(self.prmtop_path):
            raise FileNotFoundError(f"prmtop {prmtop_path!r} does not exist")
        self.settings = settings or MMSettings()
        for key, value in overrides.items():
            if not hasattr(self.settings, key):
                raise TypeError(f"unknown MMSettings field {key!r}")
            setattr(self.settings, key, value)
        self.settings.__post_init__()

        self.inventory = inventory
        self.ctx = ctx
        self.zero_driven = bool(zero_driven)
        self.reference = reference

        if dihedrals is not None:
            quartets = [tuple(int(i) for i in q) for q in dihedrals]
        elif ctx is not None:
            quartets = [tuple(int(i) for i in q) for q in ctx.dihedrals]
        elif inventory is not None:
            quartets = [tuple(int(i) for i in s.indices) for s in inventory.driven]
        else:
            raise ValueError(
                "RestrainedMinimizer needs the driven dihedrals: pass "
                "`inventory`, `ctx` or `dihedrals`"
            )
        if not quartets:
            raise ValueError("no driven dihedrals given")
        self.dihedrals: Tuple[Tuple[int, int, int, int], ...] = tuple(quartets)

        if instances is not None:
            inst = [tuple(int(i) for i in q) for q in instances]
        elif inventory is not None:
            inst = [tuple(int(i) for i in i_.indices) for i_ in inventory.instances]
        else:
            inst = []
        self.instances: Tuple[Tuple[int, int, int, int], ...] = tuple(inst)

        self.atom_types: Tuple[str, ...] = tuple(
            self._resolve_atom_types(atom_types)
        )
        self.name = "openmm-gaff" + ("-zeroed" if self.zero_driven else "-full")

        self._simulation: Any = None
        self._restraint: Any = None
        self._unit: Any = None
        self.zeroing: ZeroingReport = ZeroingReport()
        self._build()

    # -- pickling: rebuild the OpenMM objects in the worker ---------------

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_simulation"] = None
        state["_restraint"] = None
        state["_unit"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._build()

    # -- atom types ------------------------------------------------------

    def _resolve_atom_types(self, given: Optional[Sequence[str]]) -> List[str]:
        """Atom types, cross-checked across every available source."""
        from_prmtop = read_prmtop_atom_types(self.prmtop_path)
        sources: Dict[str, List[str]] = {"prmtop": from_prmtop}
        if given is not None:
            sources["argument"] = [str(t).strip() for t in given]
        if self.inventory is not None and self.inventory.topology is not None:
            sources["mol2"] = [str(t).strip() for t in self.inventory.topology.atom_types]
        for label, types in sources.items():
            if types != from_prmtop:
                raise MMError(
                    f"atom types from {label!r} differ from the prmtop's. The "
                    "atom order must be identical across the RDKit molecule, "
                    "the mol2 and the prmtop, or every index quartet addresses "
                    "the wrong atoms.\n"
                    f"  {label}: {types[:12]}{' ...' if len(types) > 12 else ''}\n"
                    f"  prmtop: {from_prmtop[:12]}"
                    f"{' ...' if len(from_prmtop) > 12 else ''}"
                )
        if self.ctx is not None and len(self.ctx.numbers) != len(from_prmtop):
            raise MMError(
                f"the molecule has {len(self.ctx.numbers)} atoms, the prmtop "
                f"{len(from_prmtop)}"
            )
        return from_prmtop

    def _quartet_key(self, quartet: Sequence[int]) -> str:
        return canonical_quartet_key([self.atom_types[int(i)] for i in quartet])

    def _bond_key(self, j: int, k: int) -> str:
        return canonical_bond_key(self.atom_types[int(j)], self.atom_types[int(k)])

    # -- construction ----------------------------------------------------

    def _build(self) -> None:
        """Build the OpenMM system, zero the torsions, add the restraints."""
        import openmm as mm
        from openmm import app, unit

        self._unit = unit
        prmtop = app.AmberPrmtopFile(self.prmtop_path)
        n_atoms = prmtop.topology.getNumAtoms()
        if n_atoms != len(self.atom_types):
            raise MMError(
                f"prmtop topology has {n_atoms} atoms, AMBER_ATOM_TYPE has "
                f"{len(self.atom_types)}"
            )
        bonds: Set[Tuple[int, int]] = set()
        for a, b in prmtop.topology.bonds():
            i, j = int(a.index), int(b.index)
            bonds.add((min(i, j), max(i, j)))
        if self.ctx is not None:
            # the atom *order* must survive antechamber and tleap, or every
            # index quartet addresses different atoms on the two sides
            prmtop_numbers = tuple(
                int(atom.element.atomic_number) for atom in prmtop.topology.atoms()
            )
            if prmtop_numbers != tuple(self.ctx.numbers):
                raise MMError(
                    "the prmtop atom order differs from the molecule's: the "
                    "index quartets would address different atoms on the MM "
                    "and reference sides.\n"
                    f"  molecule: {tuple(self.ctx.numbers)}\n"
                    f"  prmtop  : {prmtop_numbers}"
                )
            for q in self.dihedrals:
                for x, y in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3])):
                    if (min(int(x), int(y)), max(int(x), int(y))) not in bonds:
                        raise MMError(
                            f"driven torsion {tuple(q)} is not a proper torsion "
                            f"of the prmtop: no bond {x}-{y}"
                        )

        system = prmtop.createSystem(
            nonbondedMethod=app.NoCutoff,
            constraints=None,       # deviation 2 from v1 (v1: HBonds)
            rigidWater=False,
            removeCMMotion=False,
        )
        for force in system.getForces():
            force.setForceGroup(0)
        if system.getNumConstraints() != 0:  # pragma: no cover - defensive
            raise MMError(
                f"the system carries {system.getNumConstraints()} constraints; "
                "constraints=None was requested so that the MM energy is on the "
                "same unconstrained X-H surface as the reference"
            )

        self.zeroing = self._zero_torsions(mm, system, bonds)

        restraint = mm.CustomTorsionForce(RESTRAINT_EXPRESSION)
        restraint.addGlobalParameter("k", float(self.settings.force_constant_kj))
        restraint.addPerTorsionParameter("theta0")
        for q in self.dihedrals:
            restraint.addTorsion(int(q[0]), int(q[1]), int(q[2]), int(q[3]), [0.0])
        restraint.setForceGroup(int(self.settings.restraint_group))
        system.addForce(restraint)
        self._restraint = restraint

        integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
        if self.settings.platform:
            platform = mm.Platform.getPlatformByName(str(self.settings.platform))
            properties = (
                {"Threads": str(int(self.settings.cpu_threads))}
                if str(self.settings.platform) == "CPU"
                else {}
            )
            self._simulation = app.Simulation(
                prmtop.topology, system, integrator, platform, properties
            )
        else:
            self._simulation = app.Simulation(prmtop.topology, system, integrator)
        logger.info("%s: %s", self.name, self.zeroing.describe())

    def _zero_torsions(self, mm, system, bonds: Set[Tuple[int, int]]) -> ZeroingReport:
        """Set ``k = 0`` on the fitted torsions and verify the set (DESIGN.md 6.1)."""
        driven_bond_keys = sorted(
            {self._bond_key(q[1], q[2]) for q in self.dihedrals}
        )
        driven_quartet_keys = sorted({self._quartet_key(q) for q in self.dihedrals})
        if self.inventory is not None:
            # the inventory's own spelling of the fitted quartets, so the two
            # sides are compared on identical keys
            inv_keys = sorted(set(self.inventory.driven_quartet_keys))
            if inv_keys and inv_keys != driven_quartet_keys:
                raise ZeroingMismatchError(
                    "the fitted quartet keys derived from the prmtop atom types "
                    f"{driven_quartet_keys} differ from the inventory's "
                    f"{inv_keys}; the two sides are not describing the same "
                    "torsions"
                )
        driven_index_bonds = {
            tuple(sorted((int(q[1]), int(q[2])))) for q in self.dihedrals
        }

        report = ZeroingReport(
            driven_bond_keys=tuple(driven_bond_keys),
            driven_quartet_keys=tuple(driven_quartet_keys),
        )
        present: Set[str] = set()
        zeroed: Set[str] = set()
        #: ``(quartet indices, key)`` of every proper term and whether it was
        #: zeroed - the invariant is checked per term, not per key
        terms: List[Tuple[Tuple[int, int, int, int], str, bool]] = []
        n_terms = 0
        n_improper = 0
        for force in system.getForces():
            if not isinstance(force, mm.PeriodicTorsionForce):
                continue
            for index in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(index)
                quartet = (int(p1), int(p2), int(p3), int(p4))
                # AMBER stores impropers in the same force; they are not proper
                # torsions, their middle pair is not a bond, and zeroing them
                # would remove energy the frcmod's DIHE section never touches.
                proper = (
                    len(set(quartet)) == 4
                    and (min(quartet[0], quartet[1]), max(quartet[0], quartet[1])) in bonds
                    and (min(quartet[1], quartet[2]), max(quartet[1], quartet[2])) in bonds
                    and (min(quartet[2], quartet[3]), max(quartet[2], quartet[3])) in bonds
                )
                if not proper:
                    n_improper += 1
                    continue
                n_terms += 1
                key = self._quartet_key(quartet)
                present.add(key)
                if not self.zero_driven:
                    terms.append((quartet, key, False))
                    continue
                if self.settings.zeroing == "atom_types":
                    hit = self._bond_key(quartet[1], quartet[2]) in set(driven_bond_keys)
                else:  # "atom_indices" - v1 / benchmark behaviour
                    hit = (
                        tuple(sorted((quartet[1], quartet[2]))) in driven_index_bonds
                    )
                if hit:
                    force.setTorsionParameters(index, p1, p2, p3, p4, 1, 0.0, 0.0)
                    zeroed.add(key)
                    report.n_zeroed_terms += 1
                terms.append((quartet, key, bool(hit)))
        report.n_torsion_terms = n_terms
        report.n_improper_terms = n_improper
        report.present_quartet_keys = tuple(sorted(present))
        report.zeroed_quartet_keys = tuple(sorted(zeroed))

        if not self.zero_driven:
            return report
        if self.inventory is None:
            logger.warning(
                "%s: no TorsionInventory given, so the DESIGN.md 6.1 zeroing "
                "invariant could NOT be checked. The fit is only correct if "
                "this set equals what topology.update_frcmod zeroes: %s",
                self.name,
                report.zeroed_quartet_keys,
            )
            return report

        expected = set(self.inventory.zero_targets(driven_quartet_keys))
        report.expected_quartet_keys = tuple(sorted(expected))
        report.missing_from_force_field = tuple(sorted(expected - present))
        report.n_terms_on_zero_targets = sum(
            1 for _q, key, _was in terms if key in expected
        )
        report.checked = True
        over_keys = sorted(zeroed - expected)
        under_keys = sorted((expected & present) - zeroed)
        # per-term, because a key-set comparison is not sufficient: index-level
        # zeroing can hit every expected *key* and still leave other instances
        # of those keys carrying their GAFF term, which the frcmod will remove
        wrong_terms = [
            (q, key, was) for q, key, was in terms if was != (key in expected)
        ]
        if over_keys or under_keys or wrong_terms:
            message = (
                "the set of torsions zeroed here is not the set the frcmod will "
                "zero (DESIGN.md 6.1). E_MM would be missing energy the force "
                "field still contains, or vice versa, and the fitted series "
                "would absorb the difference with no diagnostic - the training "
                "RMSE is unaffected.\n"
                f"  zeroed here: {report.n_zeroed_terms} term(s), "
                f"{len(zeroed)} quartet(s): {sorted(zeroed)}\n"
                f"  topology.zero_targets: {report.n_terms_on_zero_targets} "
                f"term(s), {len(expected)} quartet(s): {sorted(expected)}\n"
                f"  over-zeroed keys: {over_keys}\n"
                f"  under-zeroed keys: {under_keys}\n"
                f"  mismatching terms ({len(wrong_terms)}): "
                + ", ".join(
                    f"{q}:{key}:{'zeroed' if was else 'left'}"
                    for q, key, was in wrong_terms[:8]
                )
                + (" ..." if len(wrong_terms) > 8 else "")
            )
            if self.settings.zeroing == "atom_indices":
                message += (
                    "\n  zeroing='atom_indices' reproduces v1's narrower, "
                    "index-level behaviour and cannot satisfy this invariant "
                    "when a fitted type pair has more than one instance; use "
                    "zeroing='atom_types' for a fit."
                )
            if self.settings.on_zeroing_mismatch == "raise":
                raise ZeroingMismatchError(message)
            logger.error("%s", message)
        if report.missing_from_force_field:
            logger.info(
                "%s: %d quartet(s) in topology.zero_targets carry no term in "
                "this force field, so there is nothing to zero for them: %s",
                self.name,
                len(report.missing_from_force_field),
                report.missing_from_force_field,
            )
        return report

    # -- convenience -----------------------------------------------------

    @property
    def simulation(self):
        """The OpenMM ``Simulation`` (built in ``__init__``)."""
        return self._simulation

    @property
    def zeroed_quartet_keys(self) -> Tuple[str, ...]:
        """The quartet keys actually zeroed - Phase 3's assertion target."""
        return self.zeroing.zeroed_quartet_keys

    def expected_zero_targets(self) -> Tuple[str, ...]:
        """``topology.TorsionInventory.zero_targets`` for the fitted quartets."""
        return self.zeroing.expected_quartet_keys

    def set_targets(self, target: Sequence[float]) -> None:
        """Retarget the restraints in place (one force covers all ``d``)."""
        values = [float(x) for x in wrap_deg(np.asarray(target, dtype=float))]
        if len(values) != len(self.dihedrals):
            raise ValueError(
                f"target has {len(values)} values, expected {len(self.dihedrals)}"
            )
        for i, (q, value) in enumerate(zip(self.dihedrals, values)):
            self._restraint.setTorsionParameters(
                i, int(q[0]), int(q[1]), int(q[2]), int(q[3]),
                [math.radians(value)],
            )
        self._restraint.updateParametersInContext(self._simulation.context)

    # -- the energies ----------------------------------------------------

    def _state(self) -> Tuple[float, float, np.ndarray]:
        """``(E_total, E_restraint, positions)`` in kcal/mol and Angstrom."""
        unit = self._unit
        state = self._simulation.context.getState(getEnergy=True, getPositions=True)
        total = float(
            state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        )
        penalty_state = self._simulation.context.getState(
            getEnergy=True, groups={int(self.settings.restraint_group)}
        )
        penalty = float(
            penalty_state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        )
        positions = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=float
        )
        return total, penalty, positions

    def _set_positions(self, positions: np.ndarray) -> None:
        unit = self._unit
        P = np.asarray(positions, dtype=float)
        if P.shape != (len(self.atom_types), 3):
            raise ValueError(
                f"positions must be ({len(self.atom_types)}, 3), got {P.shape}"
            )
        if not np.all(np.isfinite(P)):
            raise ValueError("input positions are not finite")
        self._simulation.context.setPositions(P * 0.1 * unit.nanometer)

    # -- the public minimization ----------------------------------------

    def run(
        self,
        target: Sequence[float],
        positions: np.ndarray,
        *,
        reference_positions: Optional[np.ndarray] = None,
        extra_starts: Optional[Sequence[Tuple[str, np.ndarray]]] = None,
    ) -> MMResult:
        """Minimize (or single-point) at ``target``; failures come back as data.

        Parameters
        ----------
        positions
            The starting geometry.  In ``"relaxed"`` mode this is the generator
            output, the same geometry the reference side started from - the
            DESIGN.md 11.1 default of relaxing both sides independently.
        reference_positions
            The reference-relaxed geometry, required by
            ``mm_mode = "single_point_at_reference"``.  When it is omitted the
            minimizer looks it up in the ``reference`` optimizer's memo and
            raises if it is not there, rather than silently evaluating at the
            wrong geometry.
        extra_starts
            ``(label, positions)`` pairs: further starting geometries for the
            same target.  Used only with ``mm_mode = "relaxed"`` and
            ``mm_starts = "all_available"``, and otherwise ignored (and
            recorded as ignored).  Every start is minimised and checked
            exactly as ``positions`` is, and the result with the lowest
            restrained objective among those that pass is returned; ties go to
            the earlier start, so ``positions`` wins any tie.  When no start
            passes, the result of ``positions`` is returned with its reason.
        """
        mode = self.settings.mm_mode
        use_extra = (
            mode == "relaxed"
            and self.settings.mm_starts == "all_available"
            and bool(extra_starts)
        )
        if not use_extra:
            res = self._run_one(target, positions, reference_positions)
            # the default path records nothing new unless there was something
            # to say, so its output is exactly what it was before the knob
            if extra_starts or self.settings.mm_starts != DEFAULT_MM_STARTS:
                res.meta.update(
                    mm_starts=self.settings.mm_starts,
                    n_starts_tried=1,
                    selected_start="generator",
                    n_extra_starts_ignored=len(extra_starts or ()),
                )
            return res

        t0 = time.time()
        starts: List[Tuple[str, np.ndarray]] = [("generator", positions)]
        for label, P in extra_starts or ():
            if P is None:
                continue
            P = np.asarray(P, dtype=float)
            # the same geometry twice is the same minimisation twice
            if any(P.shape == Q.shape and np.array_equal(P, Q) for _l, Q in starts):
                continue
            starts.append((str(label), P))
        results = [(label, self._run_one(target, P, None)) for label, P in starts]
        good = [
            (r.e_total, k, label, r)
            for k, (label, r) in enumerate(results)
            if r.ok and math.isfinite(r.e_total)
        ]
        if good:
            good.sort(key=lambda g: (g[0], g[1]))
            _obj, _k, label, best = good[0]
        else:
            label, best = results[0]
        objectives = {
            lab: (float(r.e_total) if math.isfinite(r.e_total) else None)
            for lab, r in results
        }
        primary = results[0][1]
        best.meta.update(
            mm_starts=self.settings.mm_starts,
            n_starts_tried=len(results),
            n_starts_ok=len(good),
            selected_start=label,
            start_objectives=objectives,
            start_reasons={lab: r.reason for lab, r in results if not r.ok},
            # how much lower than the single-start answer this point is, in
            # the objective and in E_MM (positive = lower); NaN if the
            # generator's own start failed
            objective_gain_over_generator=(
                float(primary.e_total - best.e_total)
                if primary.ok and math.isfinite(primary.e_total) else float("nan")
            ),
            e_mm_gain_over_generator=(
                float(primary.e_mm - best.e_mm)
                if primary.ok and math.isfinite(primary.e_mm) else float("nan")
            ),
        )
        best.wall_time = time.time() - t0
        return best

    def _run_one(
        self,
        target: Sequence[float],
        positions: np.ndarray,
        reference_positions: Optional[np.ndarray],
    ) -> MMResult:
        """One start: minimise (or single-point) and run every check."""
        t0 = time.time()
        mode = self.settings.mm_mode
        res = MMResult(mode=mode)
        tgt = [float(x) for x in wrap_deg(np.asarray(target, dtype=float))]
        P0 = np.asarray(positions, dtype=float)

        if mode == "single_point_at_reference":
            ref_P = self._reference_geometry(tgt, P0, reference_positions)
            start = np.asarray(ref_P, dtype=float)
        else:
            start = P0

        try:
            self.set_targets(tgt)
            self._set_positions(start)
            if mode == "relaxed":
                self._minimize_energy()
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            res.reason = f"mm_exception:{type(exc).__name__}: {exc}"
            res.wall_time = time.time() - t0
            return res

        total, penalty, P = self._state()
        if not np.all(np.isfinite(P)):
            res.reason = "mm_geometry_not_finite"
            logger.error("MM minimization returned non-finite coordinates at %s", tuple(tgt))
            res.wall_time = time.time() - t0
            return res
        res.positions = P
        res.e_total = total
        res.e_restraint = penalty
        # deviation 1 from v1: the restraint penalty is NOT part of E_MM
        res.e_mm = total - penalty
        res.angles = measure_quartets(P, self.dihedrals)
        res.max_err = max_angle_error(res.angles, tgt)
        inst = measure_quartets(P, self.instances)
        res.angles_instances = {i: float(v) for i, v in enumerate(inst)}
        res.meta.update(
            n_zeroed_terms=self.zeroing.n_zeroed_terms,
            zeroed_quartet_keys=list(self.zeroing.zeroed_quartet_keys),
            zeroing_checked=self.zeroing.checked,
            penalty_flagged=bool(
                math.isfinite(penalty)
                and abs(penalty) > float(self.settings.penalty_warn_kcal)
            ),
            angle_error_deg=res.max_err,
            backend=self.name,
            mode=mode,
        )

        if not (math.isfinite(res.e_mm) and math.isfinite(res.e_restraint)):
            res.reason = "mm_energy_not_finite"
            logger.error("MM energy is not finite at %s", tuple(tgt))
            res.wall_time = time.time() - t0
            return res
        if not np.isfinite(res.max_err):
            res.reason = "mm_angle_undefined"
            res.wall_time = time.time() - t0
            return res
        n_bad = sum(1 for v in inst if not math.isfinite(v))
        if n_bad:
            res.reason = f"mm_instance_angle_undefined:{n_bad}"
            logger.error(
                "%d torsion instance angle(s) are undefined on the minimized MM "
                "geometry; the shared design matrix needs all of them",
                n_bad,
            )
            res.wall_time = time.time() - t0
            return res

        if self.settings.check_structure and self.ctx is not None:
            same = compare_structures(
                self.ctx.mol, P, fingerprint(self.ctx.mol, start), parity_atoms=None
            )
            across = self.ctx.check(P)
            res.meta.update(
                bond_strain=same.max_bond_strain,
                ring_bond_strain=same.max_ring_bond_strain,
                clash_ratio=same.clash_ratio,
                parity_flips=same.n_parity_flips,
                stereo_changed=across.stereo_changed,
            )
            problems = same.problems or [
                p for p in across.problems if p in ("stereo_flip",)
            ]
            if problems:
                res.reason = "mm_" + problems[0]
                res.wall_time = time.time() - t0
                return res

        # NOT a 1 deg test - see the module docstring
        if res.max_err > float(self.settings.angle_tol_deg):
            res.reason = (
                f"mm_target_not_reached:{res.max_err:.2f}deg>"
                f"{self.settings.angle_tol_deg:g}"
            )
            res.wall_time = time.time() - t0
            return res

        res.ok = True
        res.wall_time = time.time() - t0
        return res

    def _minimize_energy(
        self,
        tolerance_kj_nm: Optional[float] = None,
        max_iterations: Optional[int] = None,
    ) -> None:
        unit = self._unit
        tol = (
            self.settings.tolerance_kj_nm if tolerance_kj_nm is None else tolerance_kj_nm
        )
        iters = (
            self.settings.max_iterations if max_iterations is None else max_iterations
        )
        self._simulation.minimizeEnergy(
            tolerance=float(tol) * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=int(iters),
        )

    def _reference_geometry(
        self,
        target: Sequence[float],
        positions: np.ndarray,
        explicit: Optional[np.ndarray],
    ) -> np.ndarray:
        """The reference-relaxed geometry for ``single_point_at_reference``."""
        if explicit is not None:
            return np.asarray(explicit, dtype=float)
        if self.reference is None:
            raise MMConfigurationError(
                "mm_mode='single_point_at_reference' needs the reference-relaxed "
                "geometry: pass reference_positions=..., or construct the "
                "minimizer with reference=<the ReferenceOptimizer the driver "
                "uses> so it can be read from that optimizer's memo"
            )
        hit = self.reference.cached_result(target, positions)
        if hit is None or hit.positions is None:
            raise MMConfigurationError(
                "mm_mode='single_point_at_reference': the reference optimizer "
                f"has no memoized result for target {tuple(target)} and this "
                "starting geometry, so the reference-relaxed geometry is "
                "unknown. Run reference.optimize(target, positions) first (the "
                "driver does, immediately before calling the MM side), keep "
                "ReferenceSettings.cache_size > 0, and do not reuse the "
                "minimizer out of order."
            )
        return np.asarray(hit.positions, dtype=float)

    # -- warm-start driving ---------------------------------------------

    def relax_to(
        self, positions: np.ndarray, target: Sequence[float], *, final: bool = True
    ) -> np.ndarray:
        """Restrained-minimize ``positions`` at ``target`` and return the result.

        One step of a warm-start drive.  Intermediate steps are deliberately
        loose (``drive_tolerance_kj_nm``, ``drive_max_iterations``): they only
        have to follow the restraint, the accurate relaxation happens later.
        """
        self._require_full_surface("relax_to")
        self.set_targets(target)
        self._set_positions(positions)
        if final:
            self._minimize_energy()
        else:
            self._minimize_energy(
                self.settings.drive_tolerance_kj_nm, self.settings.drive_max_iterations
            )
        _total, _penalty, P = self._state()
        if not np.all(np.isfinite(P)):
            raise MMError("restrained minimization produced non-finite coordinates")
        return P

    def drive(
        self,
        positions: np.ndarray,
        start_angles: Sequence[float],
        target: Sequence[float],
        *,
        max_step_deg: float = 15.0,
    ) -> Tuple[np.ndarray, List[float], int]:
        """Twist from ``start_angles`` to ``target`` in steps of ``max_step_deg``.

        The ``"mm"`` warm-start mode: no explicit rotation at all, the restraint
        pulls the geometry to each intermediate target.  Returns the final
        coordinates, the achieved angles and the number of steps taken.
        """
        self._require_full_surface("drive")
        start = np.asarray(start_angles, dtype=float)
        delta = np.asarray(
            wrap_deg(np.asarray(target, dtype=float) - start), dtype=float
        )
        n_steps = int(max(1, math.ceil(float(np.max(np.abs(delta))) / float(max_step_deg))))
        P = np.asarray(positions, dtype=float)
        for step in range(1, n_steps + 1):
            inter = wrap_deg(start + delta * (step / n_steps))
            P = self.relax_to(P, inter, final=(step == n_steps))
        return P, list(measure_quartets(P, self.dihedrals)), n_steps

    def _require_full_surface(self, what: str) -> None:
        if self.zero_driven:
            raise MMConfigurationError(
                f"{what}() must run on the full GAFF surface, but this "
                "minimizer was built with zero_driven=True. Driving a torsion "
                "whose terms have been zeroed removes exactly the structure "
                "that should guide it, so build a second minimizer with "
                "zero_driven=False for the warm start (the benchmark's "
                "`mm_full`)."
            )

    # -- adapter ---------------------------------------------------------

    @property
    def accepts_extra_starts(self) -> bool:
        """Whether :meth:`minimize` will use ``extra_starts``.

        The driver builds the extra starts only when this is true, so the
        ``"single"`` default costs nothing and an engine without the attribute
        (``generate.OpenMMEngine``, the synthetic surface) is never handed a
        keyword it does not take.
        """
        return (
            self.settings.mm_mode == "relaxed"
            and self.settings.mm_starts == "all_available"
        )

    def minimize(
        self,
        target: Sequence[float],
        positions: np.ndarray,
        extra_starts: Optional[Sequence[Tuple[str, np.ndarray]]] = None,
    ):
        """:class:`parametrizani2.driver.MMEngine` adapter."""
        from .driver import MMOutcome

        res = self.run(target, positions, extra_starts=extra_starts)
        return MMOutcome(
            ok=res.ok,
            e_mm=None if not math.isfinite(res.e_mm) else res.e_mm,
            e_restraint=None if not math.isfinite(res.e_restraint) else res.e_restraint,
            positions=res.positions,
            angles=res.angles or None,
            angles_instances=dict(res.angles_instances) or None,
            reason=res.reason,
            meta={**res.meta, "e_total": res.e_total, "wall_time": res.wall_time},
        )


# ==========================================================================
# the CLI stage factory (docs/api/cli.md, "what the CLI expects of the
# chemistry stages")
# ==========================================================================

#: ``cli.py``'s ``--mm-mode`` spelling -> :class:`MMSettings`'s.  The CLI says
#: ``relax``; this module has always called the same thing ``relaxed``.
_CLI_MM_MODES = {
    "relax": "relaxed",
    "relaxed": "relaxed",
    "single_point_at_reference": "single_point_at_reference",
}

#: ``cli.py``'s ``--zero-scope`` -> :attr:`MMSettings.zeroing`.  Only
#: ``central_bond`` has an implementation: it is the DESIGN 6.1 invariant,
#: i.e. every torsion on a driven central **type** bond.  ``exact`` -- zero
#: only the literal driven quartets -- is *not* the same thing as
#: ``zeroing="atom_indices"`` (which is still central-bond scoped) and has no
#: implementation here, so it is refused rather than approximated.
_CLI_ZERO_SCOPES = {
    "central_bond": "atom_types",
    "atom_types": "atom_types",
    "atom_indices": "atom_indices",
}


def make_mm_engine(
    *,
    prmtop: Optional[str] = None,
    prep: Any = None,
    specs: Optional[Sequence[Any]] = None,
    dihedrals: Optional[Sequence[Sequence[int]]] = None,
    topology: Any = None,
    inventory: Optional[TorsionInventory] = None,
    force_constant: float = DEFAULT_FORCE_CONSTANT_KJ,
    tolerance: float = DEFAULT_TOLERANCE_KJ_NM,
    mm_mode: str = "relax",
    zero_scope: str = "central_bond",
    position_constraints: bool = False,
    model: str = "ani2x",
    device: str = "cpu",
    fmax: float = 0.01,
    steps: int = 500,
    n_starts: int = 1,
    mm_starts: str = DEFAULT_MM_STARTS,
    **_unused: Any,
) -> "RestrainedMinimizer":
    """The ``mm`` stage factory the CLI discovers (DESIGN 6, 6.1).

    Builds the ``E_MM`` minimizer: GAFF torsions on the driven central type
    bonds zeroed, a ``k*(1 - cos(theta - theta0))`` restraint on all ``d``
    driven torsions, the penalty reported separately and removed from
    ``e_mm``.

    ``mm_starts`` is :attr:`MMSettings.mm_starts`.  The CLI has no flag for it
    yet, so a CLI run gets :data:`DEFAULT_MM_STARTS`; a caller that builds the
    stage itself can pass ``"all_available"``.

    Raises
    ------
    MMConfigurationError
        For ``--zero-scope exact`` and for ``--position-constraints``, neither
        of which this module implements.  Both are refused loudly: a run that
        silently ignored them would report settings it did not use.
    """
    if not prmtop:
        prmtop = getattr(prep, "prmtop", None)
    if not prmtop:
        raise MMConfigurationError(
            "the MM stage needs an AMBER prmtop; `topology.prepare_molecule` "
            "writes one unless it was called with build_topology=False"
        )
    if position_constraints:
        raise MMConfigurationError(
            "position_constraints is not implemented on the MM side: this "
            "module minimizes every atom and restrains only the driven "
            "torsions. v1's position constraints exist in "
            "`conformers.ConformerSettings.position_constraints`, which acts "
            "on the MMFF pre-minimization, and the Phase 1 benchmark "
            "recommends leaving them off for acyclic systems. Drop "
            "--position-constraints."
        )
    scope = str(zero_scope)
    if scope not in _CLI_ZERO_SCOPES:
        raise MMConfigurationError(
            f"zero_scope={scope!r} has no implementation in mm.py; "
            f"supported: {sorted(_CLI_ZERO_SCOPES)}. 'exact' (zero only the "
            "literal driven quartets) would break the DESIGN 6.1 invariant -- "
            "the exported frcmod zeroes by type, so E_MM must too."
        )
    mode = str(mm_mode)
    if mode not in _CLI_MM_MODES:
        raise MMConfigurationError(
            f"mm_mode={mode!r} must be one of {sorted(_CLI_MM_MODES)}"
        )

    ctx = None
    try:
        from .conformers import context_from_prep

        ctx = context_from_prep(
            prep, specs=specs, dihedrals=dihedrals, topology=topology
        )
    except Exception as exc:  # noqa: BLE001 - optional, and said out loud
        logger.warning(
            "MM structural checks disabled: no MoleculeContext (%s: %s)",
            type(exc).__name__, exc,
        )

    settings = MMSettings(
        force_constant_kj=float(force_constant),
        tolerance_kj_nm=float(tolerance),
        mm_mode=_CLI_MM_MODES[mode],
        mm_starts=str(mm_starts),
        zeroing=_CLI_ZERO_SCOPES[scope],
        check_structure=ctx is not None,
    )
    reference = None
    if settings.mm_mode == "single_point_at_reference":
        if ctx is None:
            raise MMConfigurationError(
                "mm_mode='single_point_at_reference' reads the geometry out of "
                "the reference optimizer's memo, which needs a MoleculeContext"
            )
        from .reference import shared_reference_optimizer

        reference = shared_reference_optimizer(
            ctx,
            instances=(
                tuple(tuple(int(i) for i in ins.indices)
                      for ins in inventory.instances)
                if inventory is not None else ()
            ),
            model=model,
            device=device,
            fmax=fmax,
            steps=steps,
            n_starts=n_starts,
        )
    return RestrainedMinimizer(
        prmtop,
        inventory=inventory,
        ctx=ctx,
        dihedrals=None if inventory is not None else dihedrals,
        settings=settings,
        zero_driven=True,
        reference=reference,
    )
