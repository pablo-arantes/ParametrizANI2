"""Torsion basis functions and design-matrix construction.

The model is the **AMBER/GAFF additive** torsion form.  Each fitted parameter
set (one per atom-type quartet) gets its own Fourier series and *there are no
cross terms*::

    E_ref(phi_1..phi_d) ~= c0 + E_MM(phi_1..phi_d)
                           + sum_q sum_{n in N_q} A_{q,n} cos(n*phi_q - delta_{q,n})

Fitting is linear least squares in the coefficients.  Instead of the
``(1 + cos(n*phi - delta))`` columns used by ParametrizANI v1 and by the
preliminary ``rotprof.py`` -- every one of which carries its own constant, so
that the constants of all active terms are mutually collinear -- this module
builds

* **one global constant column**, and
* **pure cosine / sine columns**, two per periodicity per parameter set::

      E_corr(phi) = c0 + sum_q sum_n [ a_{q,n} cos(n*phi_q) + b_{q,n} sin(n*phi_q) ]

  with the AMBER export ``A = hypot(a, b) >= 0``, ``delta = atan2(b, a)``,
  which reproduces ``A*cos(n*phi - delta)`` exactly and makes ``PK`` positive
  by construction.

Two design modes are supported (``FitSettings.design_mode``):

``nominal``
    one torsion per parameter set, evaluated at the *requested* scan angle.
    This is what v1 and ``rotprof.py`` do; kept for comparison.
``shared`` (default)
    the column of a parameter set is the **sum over every torsion instance in
    the molecule that receives those parameters**, with angles **measured on
    the relaxed geometry**.  A methyl group contributes three instances, two
    driven dihedrals that share a type quartet contribute to one column group
    (tied parameters), and torsions that are not restrained but move during
    relaxation still contribute.  ``IDIVF = 1`` is the natural companion
    because the sum over instances is explicit.

Both modes use the same code path: a column group is always a *sum over the
torsions mapped to that quartet*, so ``nominal`` is just ``shared`` restricted
to the driven torsions at their nominal angles.

All angles are in degrees and are wrapped to ``[-180, 180)`` on entry.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import wrap_deg

__all__ = [
    "GAFF_PERIODICITIES",
    "HOPKINS_PERIODICITIES",
    "V1_MULTIPLICITIES",
    "V1_PHASE_OFFSETS",
    "V1_PHASE_SHIFTS",
    "V1_RUN_SEQUENCES",
    "ROTPROF_RUN_SEQUENCES",
    "CONST_KEY",
    "BasisColumn",
    "TorsionBasis",
    "basis_periodicities",
    "default_term_priority",
    "nested_term_sequences",
    "duplicate_column_pairs",
    "legacy_design_matrix",
]

# --------------------------------------------------------------------------
# documented scientific defaults
# --------------------------------------------------------------------------

#: GAFF/GAFF2 periodicities (the package default).  ``|N| = 5`` so the
#: parameter count per quartet is ``2 * nmax = 10`` with a free phase, which
#: matches the ``2*d*nmax`` minimum-point-count rule used by the sampling side.
GAFF_PERIODICITIES: Tuple[int, ...] = (1, 2, 3, 4, 6)

#: Periodicities used in C. Hopkins' thesis (``nmax = 5``).
HOPKINS_PERIODICITIES: Tuple[int, ...] = (1, 2, 3, 4, 5)

#: ParametrizANI v1 / ``rotprof.py`` term list.  Index 0 is the ``mult=0``
#: (constant) term; indices 2 and 4 are 120-degree-offset partners of 1 and 3.
V1_MULTIPLICITIES: Tuple[int, ...] = (0, 1, 1, 2, 2, 3, 6)
V1_PHASE_OFFSETS: Tuple[float, ...] = (0.0, 0.0, 120.0, 0.0, 120.0, 0.0, 0.0)
V1_PHASE_SHIFTS: Tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1)

#: v1's six nested "run sequences" (indices into the term list above).
V1_RUN_SEQUENCES: Tuple[Tuple[int, ...], ...] = (
    (3,),
    (0, 3),
    (0, 3, 5),
    (0, 3, 5, 6),
    (0, 1, 3, 5, 6),
    (0, 1, 2, 3, 5, 6),
)

#: ``rotprof.py`` adds a seventh sequence that also activates index 4
#: (``mult=2``, ``offset=120``), the one term v1 never switches on.
ROTPROF_RUN_SEQUENCES: Tuple[Tuple[int, ...], ...] = V1_RUN_SEQUENCES + (
    (0, 1, 2, 3, 4, 5, 6),
)

#: Pseudo quartet key of the single global constant column.
CONST_KEY = "__const__"

_VALID_PHASE_MODES = ("asymmetric", "symmetric")
_VALID_CONVENTIONS = ("amber", "rotprof")


def basis_periodicities(basis: str) -> Tuple[int, ...]:
    """Periodicity set of a named basis (``gaff`` or ``hopkins``)."""
    if basis == "gaff":
        return GAFF_PERIODICITIES
    if basis == "hopkins":
        return HOPKINS_PERIODICITIES
    raise ValueError(
        f"basis {basis!r} has no fixed periodicity set; use 'gaff', 'hopkins', "
        "or pass FitSettings.periodicities explicitly"
    )


def default_term_priority(periodicities: Sequence[int]) -> Tuple[int, ...]:
    """Order in which periodicities enter the nested model-selection ladder.

    The documented default is ``3`` (sp3-sp3 three-fold barrier) first, then
    ``1`` (the one-fold asymmetry), then ``2`` (conjugation / planarity), then
    the remaining periodicities in ascending order.  v1's hard-coded order was
    ``2, 3, 6, 1``; nothing in the method depends on the choice, only the
    *path* through model space does, so it is explicit and overridable
    (``FitSettings.term_priority``).
    """
    wanted = [n for n in (3, 1, 2) if n in periodicities]
    rest = sorted(n for n in periodicities if n not in wanted)
    return tuple(wanted + rest)


def nested_term_sequences(
    periodicities: Sequence[int],
    priority: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[int, ...], ...]:
    """Nested ladder of term sets, smallest first.

    ``nested_term_sequences((1, 2, 3, 4, 6))`` gives
    ``((3,), (1, 3), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 4, 6))``:
    each level is a superset of the previous one, which is the "run sequence"
    idea of the Rotational Profiler kept, but applied **per parameter set**
    and scored by cross-validation rather than by training RMSE.
    """
    order = tuple(priority) if priority is not None else default_term_priority(periodicities)
    missing = [n for n in periodicities if n not in order]
    if missing:
        raise ValueError(f"term_priority {order} does not cover periodicities {missing}")
    order = tuple(n for n in order if n in periodicities)
    return tuple(tuple(sorted(order[: k + 1])) for k in range(len(order)))


# --------------------------------------------------------------------------
# a single design-matrix column
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BasisColumn:
    """One column of the design matrix.

    Parameters
    ----------
    kind
        ``const``   -- the single global energy offset (column of ones);
        ``cos`` / ``sin`` -- pure ``cos(n*phi)`` / ``sin(n*phi)``;
        ``legacy``  -- ``1 + sign*cos(n*phi - offset)``, the v1 /
        ``rotprof.py`` form, available for compatibility and for the
        collinearity diagnostics.
    quartet_key
        Parameter set this column belongs to (``CONST_KEY`` for the constant).
    periodicity
        ``n``.  ``0`` is only meaningful for ``legacy`` columns, where it
        produces a constant and is therefore collinear with every other
        ``legacy`` column's constant part.
    offset_deg
        Phase offset of a ``legacy`` column, in degrees.
    sign
        ``+1`` for ``1 + cos(...)``, ``-1`` for ``1 - cos(...)`` (v1's
        ``pshift``).
    convention
        ``amber`` -- ``cos(n*phi - offset)`` (v1, and what a frcmod means);
        ``rotprof`` -- ``cos(n*(phi - offset))`` (``rotprof.py``).  The two
        differ as soon as ``n >= 2`` and ``offset != 0``.
    """

    kind: str
    quartet_key: str
    periodicity: int = 0
    offset_deg: float = 0.0
    sign: float = 1.0
    convention: str = "amber"

    def __post_init__(self) -> None:
        if self.kind not in ("const", "cos", "sin", "legacy"):
            raise ValueError(f"unknown basis column kind {self.kind!r}")
        if self.convention not in _VALID_CONVENTIONS:
            raise ValueError(f"unknown phase convention {self.convention!r}")

    @property
    def label(self) -> str:
        """Short human-readable column name, used in diagnostics."""
        if self.kind == "const":
            return "const"
        if self.kind == "legacy":
            sgn = "+" if self.sign > 0 else "-"
            return (
                f"{self.quartet_key}|legacy{sgn} n={self.periodicity} "
                f"off={self.offset_deg:g}"
            )
        return f"{self.quartet_key}|{self.kind} n={self.periodicity}"

    def evaluate(self, phi_deg: np.ndarray) -> np.ndarray:
        """Evaluate the column.

        Parameters
        ----------
        phi_deg
            Angles of **every torsion instance mapped to this parameter set**,
            shape ``(n_points, n_instances)``.  The column is the sum over the
            instance axis (the additive torsion form).  Only the length is
            used for ``kind == "const"``.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_points,)``.
        """
        phi = np.asarray(phi_deg, dtype=float)
        if phi.ndim == 1:
            phi = phi[:, None]
        if self.kind == "const":
            return np.ones(phi.shape[0], dtype=float)
        if self.kind == "cos":
            return np.sum(np.cos(np.radians(self.periodicity * phi)), axis=1)
        if self.kind == "sin":
            return np.sum(np.sin(np.radians(self.periodicity * phi)), axis=1)
        # legacy
        if self.convention == "amber":
            arg = np.radians(self.periodicity * phi - self.offset_deg)
        else:
            arg = np.radians(self.periodicity * (phi - self.offset_deg))
        return np.sum(1.0 + self.sign * np.cos(arg), axis=1)


# --------------------------------------------------------------------------
# a whole basis
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TorsionBasis:
    """An ordered set of design-matrix columns."""

    columns: Tuple[BasisColumn, ...]

    # -- construction ------------------------------------------------------

    @classmethod
    def fourier(
        cls,
        term_sets: Mapping[str, Sequence[int]],
        *,
        phase_mode: str = "asymmetric",
        global_constant: bool = True,
    ) -> "TorsionBasis":
        """The ParametrizANI2 default basis: one constant + cos/sin columns.

        Parameters
        ----------
        term_sets
            ``{quartet_key: periodicities}``.  Insertion order is preserved,
            so the column order is deterministic and reproducible.
        phase_mode
            ``asymmetric`` (default) gives a ``cos`` **and** a ``sin`` column
            per periodicity, i.e. a free phase, as the Rotational Profiler
            does.  ``symmetric`` gives only the ``cos`` column, so the
            exported ``PHASE`` can only be 0 or 180 degrees -- fewer
            parameters and better transferability across stereoisomers.
        global_constant
            Include the single constant column (default, and strongly
            recommended: it is what removes the need to shift energies by a
            moving minimum).
        """
        if phase_mode not in _VALID_PHASE_MODES:
            raise ValueError(
                f"phase_mode must be one of {_VALID_PHASE_MODES}, got {phase_mode!r}"
            )
        cols: List[BasisColumn] = []
        if global_constant:
            cols.append(BasisColumn("const", CONST_KEY))
        for key, periodicities in term_sets.items():
            if key == CONST_KEY:
                raise ValueError(f"{CONST_KEY!r} is reserved for the constant column")
            seen = set()
            for raw in periodicities:
                n = int(raw)
                if n <= 0:
                    raise ValueError(
                        f"periodicity {n} is not allowed in the Fourier basis: a "
                        "zero or negative periodicity is a constant, and the "
                        "constant is a single global column "
                        "(see FitSettings.global_constant)"
                    )
                if n in seen:
                    raise ValueError(f"duplicate periodicity {n} for quartet {key!r}")
                seen.add(n)
                cols.append(BasisColumn("cos", key, n))
                if phase_mode == "asymmetric":
                    cols.append(BasisColumn("sin", key, n))
        if not cols:
            raise ValueError("empty basis: no constant and no terms")
        return cls(tuple(cols))

    @classmethod
    def legacy(
        cls,
        quartet_keys: Sequence[str],
        sequence: Sequence[int],
        *,
        multiplicities: Sequence[int] = V1_MULTIPLICITIES,
        offsets: Sequence[float] = V1_PHASE_OFFSETS,
        phase_shifts: Sequence[int] = V1_PHASE_SHIFTS,
        convention: str = "amber",
        mult0_rule: str = "first",
        allow_duplicate_columns: bool = False,
    ) -> "TorsionBasis":
        """The v1 / ``rotprof.py`` ``(1 + cos(n*phi - offset))`` basis.

        Provided for the ``basis="v1"`` compatibility mode and for the
        collinearity / duplicate-column diagnostics.  **Not** the default: see
        the module docstring.

        Parameters
        ----------
        quartet_keys
            One key per fitted dihedral, in order.  Repeating a key ties those
            dihedrals into one parameter set.
        sequence
            Indices into ``multiplicities`` that are active (a "run sequence").
        mult0_rule
            What to do with a ``mult=0`` (constant) term:
            ``first`` keeps it on the first dihedral only (``rotprof.py``),
            ``all`` keeps it on every dihedral (**exactly singular** for
            ``d >= 2``), ``none`` drops it (``rotprof_new.py``, which leaves
            the energy offset unfitted).
        allow_duplicate_columns
            If False (default) analytically identical columns raise
            ``ValueError``.  Set True only to demonstrate the failure.
        """
        if mult0_rule not in ("first", "all", "none"):
            raise ValueError(f"unknown mult0_rule {mult0_rule!r}")
        cols: List[BasisColumn] = []
        for i, key in enumerate(quartet_keys):
            for raw in sequence:
                j = int(raw)
                if j >= len(multiplicities):
                    continue
                n = int(multiplicities[j])
                if n == 0:
                    if mult0_rule == "none":
                        continue
                    if mult0_rule == "first" and i > 0:
                        continue
                cols.append(
                    BasisColumn(
                        "legacy",
                        key,
                        n,
                        float(offsets[j]),
                        1.0 if phase_shifts[j] == 1 else -1.0,
                        convention,
                    )
                )
        if not cols:
            raise ValueError("empty legacy basis: no active coefficients")
        basis = cls(tuple(cols))
        dupes = duplicate_column_pairs(basis)
        if dupes:
            msg = "; ".join(f"{a} == {b}" for a, b in dupes)
            if not allow_duplicate_columns:
                raise ValueError(
                    "legacy basis contains analytically identical columns, which "
                    f"makes the design matrix exactly singular: {msg}"
                )
            warnings.warn(
                f"legacy basis contains identical columns: {msg}",
                RuntimeWarning,
                stacklevel=2,
            )
        return basis

    # -- introspection -----------------------------------------------------

    @property
    def n_columns(self) -> int:
        return len(self.columns)

    @property
    def labels(self) -> List[str]:
        return [c.label for c in self.columns]

    @property
    def quartet_keys(self) -> List[str]:
        """Parameter-set keys, in column order, excluding the constant."""
        out: List[str] = []
        for c in self.columns:
            if c.kind != "const" and c.quartet_key not in out:
                out.append(c.quartet_key)
        return out

    def indices_for(self, quartet_key: str) -> List[int]:
        """Column indices belonging to one parameter set."""
        return [i for i, c in enumerate(self.columns) if c.quartet_key == quartet_key]

    def periodicities_for(self, quartet_key: str) -> List[int]:
        """Distinct periodicities of one parameter set, in column order."""
        out: List[int] = []
        for c in self.columns:
            if c.quartet_key == quartet_key and c.periodicity not in out:
                out.append(c.periodicity)
        return out

    @property
    def constant_index(self) -> Optional[int]:
        """Index of the global constant column, or None if there is none."""
        for i, c in enumerate(self.columns):
            if c.kind == "const":
                return i
        return None

    # -- the design matrix -------------------------------------------------

    def design_matrix(self, angles: Mapping[str, np.ndarray]) -> np.ndarray:
        """Build the design matrix.

        Parameters
        ----------
        angles
            ``{quartet_key: array}`` where ``array`` has shape
            ``(n_points, n_instances)`` (a 1-D array is read as a single
            instance).  Every quartet referenced by the basis must be present,
            all arrays must agree on ``n_points``, and all values must be
            finite -- a missing or NaN angle raises instead of silently
            producing garbage coefficients.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_points, n_columns)``.
        """
        blocks: Dict[str, np.ndarray] = {}
        n_points: Optional[int] = None
        for key, arr in angles.items():
            block = _as_angle_block(arr, key)
            if n_points is None:
                n_points = block.shape[0]
            elif block.shape[0] != n_points:
                raise ValueError(
                    f"angle block {key!r} has {block.shape[0]} points, "
                    f"expected {n_points}"
                )
            blocks[key] = block
        missing = [k for k in self.quartet_keys if k not in blocks]
        if missing:
            raise KeyError(f"no angles supplied for quartet(s) {missing}")
        if n_points is None:
            raise ValueError("no angles supplied")
        if n_points == 0:
            raise ValueError("no points to fit")

        out = np.empty((n_points, self.n_columns), dtype=float)
        dummy = np.zeros((n_points, 1))
        for j, col in enumerate(self.columns):
            block = dummy if col.kind == "const" else blocks[col.quartet_key]
            out[:, j] = col.evaluate(block)
        return out

    def describe(self) -> str:
        """One line per column; used in reports and logs."""
        return "\n".join(f"{i:3d}  {c.label}" for i, c in enumerate(self.columns))


def _as_angle_block(arr: np.ndarray, key: str) -> np.ndarray:
    block = np.asarray(arr, dtype=float)
    if block.ndim == 1:
        block = block[:, None]
    if block.ndim != 2:
        raise ValueError(
            f"angle block {key!r} must be (n_points, n_instances), "
            f"got shape {block.shape}"
        )
    if block.size and not np.all(np.isfinite(block)):
        bad = int(np.count_nonzero(~np.isfinite(block)))
        raise ValueError(f"angle block {key!r} contains {bad} non-finite value(s)")
    return wrap_deg(block)


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------


def duplicate_column_pairs(basis: TorsionBasis) -> List[Tuple[str, str]]:
    """Pairs of columns that are *analytically* identical functions.

    Catches the duplicate-column hazard of the legacy basis:
    ``cos(3*phi - 360) == cos(3*phi)``.  Under ``rotprof.py``'s
    ``cos(n*(phi - offset))`` convention an offset of 120 degrees at ``n = 3``
    or ``n = 6`` reproduces the ``offset = 0`` column *exactly*; under the
    AMBER convention ``cos(n*phi - offset)`` the condition is instead that the
    offset itself is a multiple of 360 degrees.  Any ``mult = 0`` column is a
    constant, hence a duplicate of the global constant column and of every
    other ``mult = 0`` column.
    """
    out: List[Tuple[str, str]] = []
    cols = basis.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            if _columns_identical(a, b):
                out.append((a.label, b.label))
    return out


def _columns_identical(a: BasisColumn, b: BasisColumn) -> bool:
    if _is_constant(a) and _is_constant(b):
        return True
    if a.quartet_key != b.quartet_key:
        return False
    if a.kind != b.kind or a.periodicity != b.periodicity:
        return False
    if a.kind in ("cos", "sin"):
        return True
    if a.sign != b.sign or a.convention != b.convention:
        return False
    delta = a.offset_deg - b.offset_deg
    shift = a.periodicity * delta if a.convention == "rotprof" else delta
    rem = abs(shift) % 360.0
    return rem < 1e-9 or abs(rem - 360.0) < 1e-9


def _is_constant(c: BasisColumn) -> bool:
    return c.kind == "const" or (c.kind == "legacy" and c.periodicity == 0)


def legacy_design_matrix(
    phis_deg: np.ndarray,
    sequence: Sequence[int],
    *,
    multiplicities: Sequence[int] = V1_MULTIPLICITIES,
    offsets: Sequence[float] = V1_PHASE_OFFSETS,
    phase_shifts: Sequence[int] = V1_PHASE_SHIFTS,
    convention: str = "rotprof",
    mult0_rule: str = "first",
) -> Tuple[np.ndarray, List[str]]:
    """Design matrix of ``rotprof.py`` / v1, for the collinearity analysis.

    Parameters
    ----------
    phis_deg
        ``(n_points, d)`` nominal dihedral values, one column per dihedral.
    sequence
        Active term indices (a run sequence).
    convention
        ``rotprof`` (the default here, because this reproduces ``rotprof.py``)
        or ``amber`` (v1).
    mult0_rule
        ``first`` (``rotprof.py``), ``all`` (exactly singular for ``d >= 2``)
        or ``none`` (``rotprof_new.py``).

    Returns
    -------
    (A, labels)
        Column order is dihedral-major then term index ascending, exactly as
        ``rotprof.py``'s ``coeff_map``.
    """
    phis = np.asarray(phis_deg, dtype=float)
    if phis.ndim == 1:
        phis = phis[:, None]
    keys = [f"dih{i + 1}" for i in range(phis.shape[1])]
    basis = TorsionBasis.legacy(
        keys,
        sequence,
        multiplicities=multiplicities,
        offsets=offsets,
        phase_shifts=phase_shifts,
        convention=convention,
        mult0_rule=mult0_rule,
        allow_duplicate_columns=True,
    )
    angles = {k: phis[:, i] for i, k in enumerate(keys)}
    return basis.design_matrix(angles), basis.labels
