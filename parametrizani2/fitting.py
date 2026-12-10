"""Linear least-squares torsion fitting engine.

This replaces the preliminary ``rotprof.py`` n-dimensional fitter.  The model
is unchanged in physics -- the AMBER/GAFF *additive* torsion form, no cross
terms (see :mod:`parametrizani2.basis`) -- but the linear algebra, the energy
reference, the design matrix, the model selection and the export are all
different:

* **basis** -- ``(1 + cos(n phi - delta))`` columns, whose constants are all
  mutually collinear, with a ``mult=0`` term kept on dihedral 1 only, are
  replaced by **one global constant plus pure cos/sin columns**
  (:class:`~parametrizani2.basis.TorsionBasis`).
* **numerics** -- the normal equations and the hand-written Gauss-Jordan
  inverse are replaced by ``np.linalg.lstsq`` on the **column-scaled** matrix
  with an explicit ``rcond``, a reported rank and condition number, and a
  pivoted QR that names *which* columns are dependent.
* **energy reference** -- each profile was shifted by its own (moving)
  minimum; now nothing is shifted and ``c0`` absorbs the offset.
* **design matrix** -- nominal scan angles only; now ``shared`` mode sums over
  **every torsion instance** that receives the parameters, at the angles
  measured on the relaxed geometry.
* **periodic duplicates** -- ``-180``/``+180`` were counted twice; now
  everything is wrapped to ``[-180, 180)`` and de-duplicated.
* **model selection** -- the largest term set always won; now it is chosen by
  k-fold cross-validated RMSE, per parameter set.
* **weights** -- v1 multiplied rows by ``w`` (minimising ``sum w^2 r^2``); now
  rows are multiplied by ``sqrt(w)``.
* **export** -- negative ``PK`` and a silently dropped ``mult=0`` constant are
  replaced by ``PK >= 0`` with the phase folded in, and the unexportable
  constant is reported explicitly.

Energy reference and the constant (important)
---------------------------------------------
Nothing is shifted by a minimum.  Absolute ``E_ref`` and ``E_MM`` go in and
the fitted constant ``c0`` absorbs the offset::

    E_fit = E_MM + c0 + sum_q sum_n [a cos(n phi_q) + b sin(n phi_q)]

The exported AMBER energy of the same parameters is
``sum_q sum_n A (1 + cos(n phi_q - delta))``, whose constant part is
``sum A``.  Therefore

    E_fit - E_amber = c0 - sum(A) = const

**The fitted constant is not exportable to any force field.**  A frcmod cannot
carry a constant: ``periodicity = 0`` is not a legal AMBER torsion term, and
v1 silently dropped it (its ``_format_frcmod_params`` skips
``periodicity <= 0``), so a ~26.8 kcal/mol offset never reached the force
field.  That is physically harmless -- it shifts every conformer equally --
but it means **all comparisons must be on relative energies** (see
:func:`rmse_relative`).

A ``basis="v1"`` compatibility mode (:func:`fit_v1_profile`) reproduces v1
bit-for-bit for the ``d = 1`` regression, including the behaviours above.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .basis import (
    CONST_KEY,
    GAFF_PERIODICITIES,
    V1_MULTIPLICITIES,
    V1_PHASE_OFFSETS,
    V1_PHASE_SHIFTS,
    V1_RUN_SEQUENCES,
    TorsionBasis,
    basis_periodicities,
    legacy_design_matrix,
    nested_term_sequences,
)
from .types import (
    DihedralSpec,
    FitResult,
    FitSettings,
    FitTerm,
    ParameterSet,
    SamplePoint,
    TorsionInstance,
    wrap_deg,
)

logger = logging.getLogger(__name__)

__all__ = [
    "SolveResult",
    "solve_lls",
    "FitData",
    "InstanceKeyingError",
    "fit_data_from_arrays",
    "build_fit_data",
    "preprocess",
    "compute_weights",
    "term_ladders",
    "select_term_sets",
    "cv_rmse",
    "training_rmse",
    "fit",
    "fit_surface",
    "amber_terms_from_coefficients",
    "amber_correction",
    "canonical_torsion_series",
    "fitted_energies",
    "nominal_multiplicity_warning",
    "rmse_relative",
    "frcmod_dihe_lines",
    "constant_offset",
    "to_frcmod",
    "V1FitResult",
    "fit_v1_profile",
    "legacy_rotprof_fit",
    "V1_SMALL_REAL",
]

#: v1's ``utils.SMALL_REAL``, used in its "is the MM minimum non-zero" test.
V1_SMALL_REAL = 1.0e-8


# ==========================================================================
# 1. the linear solver
# ==========================================================================


@dataclass
class SolveResult:
    """Outcome of one weighted least-squares solve."""

    coeffs: np.ndarray
    rank: int
    n_columns: int
    n_points: int
    condition_number: float
    singular_values: np.ndarray
    rank_deficient: bool
    dependent_columns: List[int] = field(default_factory=list)
    dependent_labels: List[str] = field(default_factory=list)
    column_norms: Optional[np.ndarray] = None
    messages: List[str] = field(default_factory=list)

    @property
    def n_free_params(self) -> int:
        """Columns that are actually determined by the data."""
        return self.rank


def solve_lls(
    A: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    rcond: float = 1e-10,
    labels: Optional[Sequence[str]] = None,
    cond_warn: float = 1e3,
    on_rank_deficient: str = "warn",
    col_zero_tol: float = 1e-12,
    ridge: float = 0.0,
    quiet: bool = False,
    context: str = "",
) -> SolveResult:
    """Weighted linear least squares with column scaling.

    Minimises ``sum_m w_m (y_m - (A c)_m)^2`` by multiplying each row by
    ``sqrt(w_m)`` -- *not* by ``w_m``, which is what v1 does and which
    effectively minimises ``sum w^2 r^2``.

    Every column is divided by its 2-norm before the solve and the
    coefficients are unscaled afterwards.  This is a pure conditioning
    improvement (it does not change the minimiser in exact arithmetic) and it
    makes ``rcond`` and the reported condition number meaningful: the columns
    of a torsion design matrix differ in norm by orders of magnitude once a
    ``shared`` column sums several instances.

    ``rcond`` is explicit (never ``None``) so that rank decisions are
    reproducible; ``np.linalg.lstsq``'s default depends on the matrix shape
    and on the machine epsilon.

    A column whose norm is below ``col_zero_tol`` times the largest column
    norm is treated as identically zero (coefficient 0) and reported, rather
    than scaled up -- scaling a numerically empty column to unit norm would
    promote rounding noise to a real basis function.

    Raises
    ------
    ValueError
        On non-finite input, shape mismatch, negative weights, or when
        ``on_rank_deficient == "raise"`` and the matrix is rank deficient.
        Never returns silently wrong coefficients.
    """
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if A.ndim != 2:
        raise ValueError(f"design matrix must be 2-D, got shape {A.shape}")
    n_points, n_cols = A.shape
    if y.shape[0] != n_points:
        raise ValueError(f"y has {y.shape[0]} entries, design matrix has {n_points} rows")
    if n_points == 0 or n_cols == 0:
        raise ValueError("nothing to solve: empty design matrix")
    if not np.all(np.isfinite(A)):
        raise ValueError("design matrix contains non-finite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("target vector contains non-finite values")

    if weights is None:
        w = np.ones(n_points, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape[0] != n_points:
            raise ValueError(f"weights have {w.shape[0]} entries, expected {n_points}")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights contain non-finite values")
        if np.any(w < 0):
            raise ValueError("weights must be non-negative")
        if not np.any(w > 0):
            raise ValueError("all weights are zero")

    sw = np.sqrt(w)
    Aw = A * sw[:, None]
    yw = y * sw

    messages: List[str] = []
    norms = np.sqrt(np.sum(Aw * Aw, axis=0))
    # A column whose norm is negligible against the largest one carries no
    # information: scaling it to unit norm would turn rounding noise into a
    # full-looking column and hand it a huge coefficient.  Zero it instead and
    # say so -- this is what happens to sin(n*phi) when the sampling aliases
    # the periodicity n (e.g. n=6 on a 30 degree grid).
    biggest = float(np.max(norms)) if norms.size else 0.0
    zero_cols = np.flatnonzero(norms <= max(0.0, col_zero_tol * biggest))
    safe = norms.copy()
    safe[zero_cols] = 1.0
    for j in zero_cols:
        name = labels[j] if labels is not None else f"column {j}"
        messages.append(
            f"column {name!r} is numerically zero after weighting "
            f"(norm {norms[j]:.3e} vs {biggest:.3e}); its coefficient is set to 0"
        )
    As = Aw / safe
    if zero_cols.size:
        As[:, zero_cols] = 0.0

    # --- optional ridge on the cosine/sine columns (never the constant) ---
    #
    # On a shared central bond every torsion is the same dihedral shifted by
    # the substituent angle, so the quartets' columns at a given periodicity
    # are near-parallel.  Least squares is then free to reproduce the surface
    # with large cancelling amplitudes -- on 1-butanol, max|PK| = 1,632.96 for
    # a 6.8 kcal/mol correction -- which fits the energies and destroys the
    # gradients.  The degenerate directions carry no signal, so penalising
    # them costs almost no accuracy and picks the **minimum-norm** member of
    # a family the data cannot distinguish.  That is the defensible choice
    # among equally good fits, and it is the only one that transfers.
    #
    # Columns are already scaled to unit norm, so one lambda is comparable
    # across them.  The constant column is the energy offset and must stay
    # free, or the fit is biased toward zero mean energy.
    As_solve, yw_solve = As, yw
    if ridge and ridge > 0.0:
        pen = np.ones(n_cols)
        if labels is not None:
            for j, name in enumerate(labels):
                if CONST_KEY in str(name) or str(name).strip().lower() == "const":
                    pen[j] = 0.0
        pen[zero_cols] = 0.0
        rows = np.flatnonzero(pen > 0)
        if rows.size:
            aug = np.zeros((rows.size, n_cols))
            aug[np.arange(rows.size), rows] = math.sqrt(float(ridge))
            As_solve = np.vstack([As, aug])
            yw_solve = np.concatenate([yw, np.zeros(rows.size)])

    # Rank and conditioning are properties of the DATA, not of the penalty.
    # They must always be measured on the unaugmented system: a ridge term
    # makes any matrix full rank, so taking them from the augmented solve
    # would silently suppress the "rank deficient" and "fewer points than
    # parameters" diagnostics -- hiding an aliased basis or an
    # underdetermined fit behind the regularizer.  Measured, before this was
    # separated: both of those warnings stopped firing.
    sol_plain, _res, rank, sv = np.linalg.lstsq(As, yw, rcond=rcond)
    rank = int(rank)

    if As_solve is As:
        coeffs = sol_plain / safe
    else:
        sol_ridge, _r2, _rk2, _sv2 = np.linalg.lstsq(As_solve, yw_solve, rcond=rcond)
        coeffs = sol_ridge / safe

    cond = float("inf")
    if sv.size and sv[-1] > 0:
        cond = float(sv[0] / sv[-1])

    rank_deficient = rank < n_cols
    dependent: List[int] = list(zero_cols)
    if rank_deficient:
        dependent = _dependent_columns(As, rank)
        dep_names = [labels[j] if labels is not None else str(j) for j in dependent]
        messages.append(
            f"rank deficient: rank {rank} < {n_cols} columns; "
            f"linearly dependent column(s): {dep_names}"
        )
    if n_points < n_cols:
        messages.append(
            f"fewer points ({n_points}) than parameters ({n_cols}): the fit is "
            "underdetermined and the minimum-norm solution is reported"
        )
    if not rank_deficient and math.isfinite(cond) and cond > cond_warn:
        messages.append(
            f"ill-conditioned design matrix: condition number {cond:.3e} "
            f"(column-scaled) exceeds cond_warn={cond_warn:.1e}"
        )

    dep_labels = [labels[j] if labels is not None else str(j) for j in dependent]
    out = SolveResult(
        coeffs=coeffs,
        rank=rank,
        n_columns=n_cols,
        n_points=n_points,
        condition_number=cond,
        singular_values=sv,
        rank_deficient=rank_deficient,
        dependent_columns=dependent,
        dependent_labels=dep_labels,
        column_norms=norms,
        messages=messages,
    )

    if messages and not quiet:
        prefix = f"{context}: " if context else ""
        for m in messages:
            logger.warning("%s%s", prefix, m)
        warnings.warn(prefix + "; ".join(messages), RuntimeWarning, stacklevel=2)
    if rank_deficient and on_rank_deficient == "raise":
        raise ValueError(
            "rank-deficient design matrix and on_rank_deficient='raise': "
            + "; ".join(messages)
        )
    return out


def _dependent_columns(As: np.ndarray, rank: int) -> List[int]:
    """Columns a pivoted QR puts last, i.e. the linearly dependent ones."""
    try:
        from scipy.linalg import qr as _qr  # local import: keeps numpy-only use working

        _q, _r, piv = _qr(As, mode="economic", pivoting=True)
        return sorted(int(p) for p in piv[rank:])
    except Exception:  # pragma: no cover - scipy is a declared dependency
        logger.warning("scipy pivoted QR unavailable; dependent columns not identified")
        return []


# ==========================================================================
# 2. the data the fit sees
# ==========================================================================


@dataclass
class FitData:
    """Angles and energies of the points that go into one fit.

    Attributes
    ----------
    angles
        ``{quartet_key: (n_points, n_instances) degrees}``.  One block per
        *parameter set*; the instance axis is summed when the design matrix is
        built, which is what implements both the ``shared`` design mode and
        tied parameters.
    e_ref, e_mm
        Absolute energies in kcal/mol.  Never shifted.
    weights
        Per-point weights (``1`` for the default uniform mode).
    atom_types
        ``{quartet_key: atom-type quartet or None}``, carried into the
        exported :class:`~parametrizani2.types.ParameterSet`.
    """

    angles: Dict[str, np.ndarray]
    e_ref: np.ndarray
    e_mm: np.ndarray
    weights: np.ndarray
    atom_types: Dict[str, Optional[Tuple[str, str, str, str]]] = field(default_factory=dict)
    point_ids: Optional[np.ndarray] = None
    n_dropped: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    #: keys of the parameter sets the *driven* dihedrals carry.  Model
    #: selection visits these first (see :func:`select_term_sets`), so that
    #: when two parameter sets have aliased design columns -- a methyl's
    #: three instances make its ``cos(3 phi)`` column proportional to the
    #: driven quartet's -- the amplitude lands on the torsion the caller
    #: actually asked to parameterize rather than on a spectator.  Empty
    #: means "not recorded", which is the same as "all of them": the scan is
    #: then simply ``sorted(angles)``.
    driven_keys: List[str] = field(default_factory=list)
    #: ``(n_points, d)`` degrees: each point's **driven** dihedral angles, in
    #: the order the dihedrals were specified.  Used for one thing only --
    #: keying the cross-validation folds on the point instead of on its row
    #: position (:func:`_fold_order`).  ``None`` means "not recorded"; the
    #: fold key then falls back to the angle blocks themselves.
    driven_angles: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.angles = {k: _as_block(v, k) for k, v in self.angles.items()}
        self.e_ref = np.asarray(self.e_ref, dtype=float).ravel()
        self.e_mm = np.asarray(self.e_mm, dtype=float).ravel()
        self.weights = np.asarray(self.weights, dtype=float).ravel()
        n = self.e_ref.shape[0]
        if self.driven_angles is not None:
            self.driven_angles = _as_block(self.driven_angles, "driven_angles")
            if self.driven_angles.shape[0] != n:
                raise ValueError(
                    f"driven_angles has {self.driven_angles.shape[0]} rows, "
                    f"e_ref has {n}"
                )
        if self.e_mm.shape[0] != n:
            raise ValueError(
                f"e_mm has {self.e_mm.shape[0]} entries, e_ref has {n}"
            )
        if self.weights.shape[0] != n:
            raise ValueError(
                f"weights have {self.weights.shape[0]} entries, e_ref has {n}"
            )
        for key, block in self.angles.items():
            if block.shape[0] != n:
                raise ValueError(
                    f"angle block {key!r} has {block.shape[0]} points, e_ref has {n}"
                )

    @property
    def n_points(self) -> int:
        return int(self.e_ref.shape[0])

    @property
    def keys(self) -> List[str]:
        return list(self.angles.keys())

    @property
    def delta(self) -> np.ndarray:
        """``E_ref - E_MM``, the quantity the torsion series must reproduce."""
        return self.e_ref - self.e_mm

    @property
    def all_angles(self) -> np.ndarray:
        """Every angle column, concatenated; used for de-duplication."""
        if not self.angles:
            return np.zeros((self.n_points, 0))
        return np.hstack([self.angles[k] for k in self.angles])

    def take(self, idx: Sequence[int]) -> "FitData":
        """A new :class:`FitData` with only the selected points."""
        index = np.asarray(idx, dtype=int)
        return FitData(
            angles={k: v[index] for k, v in self.angles.items()},
            e_ref=self.e_ref[index],
            e_mm=self.e_mm[index],
            weights=self.weights[index],
            atom_types=dict(self.atom_types),
            point_ids=None if self.point_ids is None else self.point_ids[index],
            n_dropped=dict(self.n_dropped),
            notes=list(self.notes),
            driven_keys=list(self.driven_keys),
            driven_angles=(None if self.driven_angles is None
                           else self.driven_angles[index]),
        )


def _as_block(arr, key: str) -> np.ndarray:
    block = np.asarray(arr, dtype=float)
    if block.ndim == 1:
        block = block[:, None]
    if block.ndim != 2:
        raise ValueError(
            f"angle block {key!r} must be (n_points, n_instances), got {block.shape}"
        )
    return block


def fit_data_from_arrays(
    angles_deg: np.ndarray,
    e_ref: Sequence[float],
    e_mm: Optional[Sequence[float]] = None,
    *,
    keys: Optional[Sequence[str]] = None,
    atom_types: Optional[Mapping[str, Tuple[str, str, str, str]]] = None,
    weights: Optional[Sequence[float]] = None,
) -> FitData:
    """Build :class:`FitData` from a plain ``(n_points, d)`` angle array.

    This is the ``nominal`` design mode: one torsion per fitted dihedral, at
    its nominal angle.  Two dihedrals given the **same key** are *tied*: they
    become one parameter set whose column is the sum of their contributions.

    Parameters
    ----------
    angles_deg
        ``(n_points, d)``; a 1-D array is read as ``d = 1``.
    e_mm
        MM energies with the fitted torsions zeroed.  ``None`` means zeros,
        i.e. fit the reference surface itself.
    keys
        Quartet key per dihedral; defaults to ``dih1 .. dihd``.
    """
    phis = np.asarray(angles_deg, dtype=float)
    if phis.ndim == 1:
        phis = phis[:, None]
    if phis.ndim != 2:
        raise ValueError(f"angles must be (n_points, d), got shape {phis.shape}")
    n, d = phis.shape
    if keys is None:
        keys = [f"dih{i + 1}" for i in range(d)]
    if len(keys) != d:
        raise ValueError(f"{len(keys)} keys for {d} dihedrals")

    ref = np.asarray(e_ref, dtype=float).ravel()
    mm = np.zeros(n) if e_mm is None else np.asarray(e_mm, dtype=float).ravel()
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).ravel()

    blocks: Dict[str, List[np.ndarray]] = {}
    for i, key in enumerate(keys):
        blocks.setdefault(key, []).append(phis[:, i])
    angles = {k: np.column_stack(v) for k, v in blocks.items()}
    types = {k: (tuple(atom_types[k]) if atom_types and k in atom_types else None)
             for k in angles}
    # every dihedral the caller handed in is a driven one here
    return FitData(angles=angles, e_ref=ref, e_mm=mm, weights=w, atom_types=types,
                   driven_keys=list(angles), driven_angles=phis.copy())


class InstanceKeyingError(ValueError):
    """The ``TorsionInstance`` list does not match the stored angles.

    ``SamplePoint.angles_instances`` is a ``{position: angle}`` dict keyed by
    index into a ``TorsionInstance`` list that the point does **not** carry
    (DESIGN 5.2).  Handing a refit a different list of the same length is
    therefore undetectable from the dict alone, and silently assigns every
    measured angle to the wrong parameter set.  Phase 3 measured it: a
    permuted 18-instance list on 1-butanol takes the true full-grid RMSE
    from 0.38 to 17.34 kcal/mol while the training RMSE moves by 0.01, and
    on CH3CH2SSCH2OH from 1.97 to 66.99 with a training RMSE that is
    *lower* than the correct fit's.

    Raised before any fitting happens.
    """


def _verify_driven_instances_present(
    specs: Sequence[DihedralSpec],
    instances: Sequence[TorsionInstance],
    settings: FitSettings,
) -> None:
    """Every driven index quartet must appear in the instance list.

    Weaker than :func:`_verify_instance_keying` and used only on the paths
    that do not read the position-keyed ``angles_instances`` dict, where the
    positional hazard does not exist but fitting a list that simply does not
    contain the driven torsion still has to be refused.
    """
    if getattr(settings, "verify_instance_keying", "raise") == "off":
        return
    have = set()
    for inst in instances:
        idx = tuple(int(i) for i in inst.indices)
        have.add(idx)
        have.add(tuple(reversed(idx)))
    missing = [
        f"{s.name or s.indices} {tuple(int(i) for i in s.indices)}"
        for s in specs
        if tuple(int(i) for i in s.indices) not in have
    ]
    if missing:
        message = (
            "the TorsionInstance list does not contain the driven dihedral(s) "
            + ", ".join(missing)
            + f"; the list has {len(instances)} instance(s). The driven "
            "torsions must receive the fitted parameters too."
        )
        if getattr(settings, "verify_instance_keying", "raise") == "raise":
            raise InstanceKeyingError(message)
        logger.error("%s", message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _verify_instance_keying(
    points: Sequence[SamplePoint],
    specs: Sequence[DihedralSpec],
    instances: Sequence[TorsionInstance],
    settings: FitSettings,
) -> List[str]:
    """Cross-check a ``shared``-mode instance list against the data.

    Three checks, in increasing strength:

    (a) the highest key in ``angles_instances`` pins the *length* of the list
        that wrote it, which catches a truncated or extended list;
    (b) each driven dihedral must appear in the instance list, and the angle
        stored at its position must equal the driven angle measured on the
        same geometry.  Both numbers come from the same geometry measured by
        the same code, so they agree exactly when the list is right;
    (c) when the point carries the **geometry** the angles were measured on,
        *every* position is re-measured from the instance list's own
        ``(i,j,k,l)`` indices and compared.  This needs no positional
        bookkeeping at all and so catches **any** wrong list.

    (a) and (b) alone leave a gap, and it is not a small one: a permutation
    that keeps every *driven* position in place and only moves the
    **non-driven** instances passes them silently.  Measured on the committed
    grids:

    * 1-butanol (18 instances, driven at positions 0 and 9, the other 16
      permuted) -- true full-grid RMSE **0.376 -> 24.20 kcal/mol** while the
      *training* RMSE moves by +0.042; the driven ``c3-c3-c3-c3`` set comes
      out empty and ``hc-c3-c3-oh`` acquires a 14.3 kcal/mol ``n = 1`` term;
    * CH3CH2SSCH2OH (7 instances, only **four** of them non-driven) --
      **2.37 -> 134.83 kcal/mol** with a training RMSE that does not move at
      all, to four decimals.

    That is what (c) closes.  A permutation *within* one quartet key is
    genuinely harmless, because those instances enter the design matrix as a
    sum; it is a swap across keys that does the damage.

    When (c) cannot be run -- no stored geometry on any point -- the gap is
    **reported** (returned as a note, which ``build_fit_data`` puts into
    ``FitData.notes`` and ``fit`` into ``FitResult.warnings``, and logged at
    warning level) instead of being left silent.

    Returns
    -------
    list of str
        Notes to carry into the fit record.
    """
    notes: List[str] = []
    mode = getattr(settings, "verify_instance_keying", "raise")
    if mode == "off":
        return notes
    if mode not in ("raise", "warn"):
        raise ValueError(
            "verify_instance_keying must be 'raise', 'warn' or 'off', got "
            f"{mode!r}"
        )

    tol = float(getattr(settings, "instance_keying_tol_deg", 1.0))

    # (a) the dict's own key range pins the length of the list that wrote it.
    # build_fit_data requires every position 0..n-1 to be present, so the
    # highest key seen must be exactly len(instances) - 1.  This catches a
    # truncated or extended list even when the driven positions happen to
    # survive -- which they do when the dropped instance is at the end.
    seen = {
        int(k)
        for p in points
        if p.ok and p.angles_instances
        for k in p.angles_instances
    }
    if seen:
        implied = max(seen) + 1
        if implied != len(instances):
            message = (
                f"the TorsionInstance list has {len(instances)} entries but "
                f"SamplePoint.angles_instances is keyed up to position "
                f"{max(seen)}, implying a list of {implied}. "
                "angles_instances is keyed by POSITION in the instance list "
                "(DESIGN 5.2), so these are not the same list and the fit "
                "would mis-assign measured angles to parameter sets."
            )
            if mode == "raise":
                raise InstanceKeyingError(message)
            logger.error("%s", message)
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            return notes

    by_indices: Dict[Tuple[int, ...], int] = {}
    for pos, inst in enumerate(instances):
        idx = tuple(int(i) for i in inst.indices)
        by_indices.setdefault(idx, pos)
        by_indices.setdefault(tuple(reversed(idx)), pos)

    positions: List[Optional[int]] = []
    missing: List[str] = []
    for spec in specs:
        idx = tuple(int(i) for i in spec.indices)
        pos = by_indices.get(idx)
        positions.append(pos)
        if pos is None:
            missing.append(f"{spec.name or idx} {idx}")
    if missing:
        message = (
            "the TorsionInstance list does not contain the driven dihedral(s) "
            + ", ".join(missing)
            + f"; the list has {len(instances)} instance(s). "
            "SamplePoint.angles_instances is keyed by position in this list, "
            "so a list that does not contain the driven torsions cannot be "
            "the list that measured them (DESIGN 5.2)."
        )
        if mode == "raise":
            raise InstanceKeyingError(message)
        logger.error("%s", message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        return notes

    source_name = "angles_mm" if settings.angle_source == "mm" else "angles_ref"
    n_checked = 0
    worst = 0.0
    worst_detail = ""
    for p in points:
        if not p.ok or not p.angles_instances:
            continue
        driven = p.angles_mm if settings.angle_source == "mm" else p.angles_ref
        if driven is None or len(driven) != len(specs):
            continue
        for k, pos in enumerate(positions):
            stored = p.angles_instances.get(int(pos))  # type: ignore[arg-type]
            if stored is None or not math.isfinite(float(stored)):
                continue
            delta = abs(float(wrap_deg(float(stored) - float(driven[k]))))
            n_checked += 1
            if delta > worst:
                worst = delta
                worst_detail = (
                    f"point {p.point_id}, driven dihedral {k} "
                    f"({specs[k].name or specs[k].indices}) at instance "
                    f"position {pos}: {source_name}={driven[k]:.4f} deg but "
                    f"angles_instances[{pos}]={float(stored):.4f} deg"
                )
    if n_checked and worst > tol:
        message = (
            "the TorsionInstance list is not the list that measured "
            "SamplePoint.angles_instances: the angle stored at a driven "
            f"torsion's position disagrees with {source_name} by {worst:.4f} "
            f"deg (tolerance {tol} deg).\n  {worst_detail}\n"
            "angles_instances is keyed by POSITION in the instance list "
            "(DESIGN 5.2), so this fit would assign measured angles to the "
            "wrong parameter sets. The training RMSE does not reveal it: on "
            "1-butanol a permuted list moves the true full-grid RMSE from "
            "0.38 to 17.34 kcal/mol while the training RMSE moves by 0.01.\n"
            "Pass the instance list that produced the points (a PointStore "
            "records it), or refit with design_mode='nominal'."
        )
        if mode == "raise":
            raise InstanceKeyingError(message)
        logger.error("%s", message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        return notes
    if not n_checked:
        logger.warning(
            "shared-mode instance keying could NOT be verified at the driven "
            "positions: no point carried both angles_instances and %s. The fit "
            "is only correct if the instance list is the one that measured "
            "those angles (DESIGN 5.2).", source_name,
        )

    # (c) every position, re-measured from the instance list's own atom
    # indices on the geometry the angles were measured on.  This is the only
    # check that does not rely on positional bookkeeping, so it is the only
    # one that catches a permutation of the NON-driven instances.
    notes += _verify_instance_keying_against_geometry(
        points, instances, settings, mode, tol
    )
    return notes


def _verify_instance_keying_against_geometry(
    points: Sequence[SamplePoint],
    instances: Sequence[TorsionInstance],
    settings: FitSettings,
    mode: str,
    tol: float,
) -> List[str]:
    """Re-measure every instance angle from the stored geometry and compare.

    ``TorsionInstance.indices`` is an atom-index quartet, so measuring it on
    the point's own geometry needs no positional convention; comparing the
    result with ``angles_instances[position]`` therefore verifies the whole
    list, not just the driven positions.  Returns the notes to record.
    """
    from .topology import measure_dihedrals  # local: keeps the import graph flat

    notes: List[str] = []
    geom_name = "geom_ref" if settings.angle_source == "ref" else "geom_mm"
    quartets = [tuple(int(i) for i in inst.indices) for inst in instances]
    n_atoms_needed = (max((max(q) for q in quartets), default=-1)) + 1

    n_points_checked = 0
    n_positions_checked = 0
    worst = 0.0
    detail = ""
    for p in points:
        if not p.ok or not p.angles_instances:
            continue
        geom = getattr(p, geom_name, None)
        if geom is None:
            continue
        arr = np.asarray(geom, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
            continue
        if arr.shape[0] < n_atoms_needed:
            message = (
                f"the TorsionInstance list addresses atom "
                f"{n_atoms_needed - 1} but point {p.point_id}'s {geom_name} has "
                f"only {arr.shape[0]} atoms: this list is not this molecule's."
            )
            if mode == "raise":
                raise InstanceKeyingError(message)
            logger.error("%s", message)
            warnings.warn(message, RuntimeWarning, stacklevel=4)
            return notes
        measured = measure_dihedrals(arr, quartets)
        n_points_checked += 1
        for pos, value in enumerate(measured):
            stored = p.angles_instances.get(pos)
            if stored is None or not math.isfinite(float(stored)):
                continue
            if not math.isfinite(float(value)):
                continue
            n_positions_checked += 1
            delta = abs(float(wrap_deg(float(stored) - float(value))))
            if delta > worst:
                worst = delta
                detail = (
                    f"point {p.point_id}, instance position {pos} "
                    f"{quartets[pos]}: angles_instances[{pos}]="
                    f"{float(stored):.4f} deg but the same quartet measured on "
                    f"{geom_name} is {float(value):.4f} deg"
                )

    if n_positions_checked and worst > tol:
        message = (
            "the TorsionInstance list is not the list that measured "
            "SamplePoint.angles_instances: re-measuring every instance from "
            "its own atom indices on the stored geometry disagrees with the "
            f"stored angle by {worst:.4f} deg (tolerance {tol} deg).\n"
            f"  {detail}\n"
            "angles_instances is keyed by POSITION in the instance list "
            "(DESIGN 5.2). A permutation that leaves the DRIVEN positions in "
            "place passes every other check and is still catastrophic: "
            "measured on the 1-butanol grid, the true full-grid RMSE goes "
            "from 0.376 to 24.20 kcal/mol while the training RMSE moves by "
            "+0.042; on CH3CH2SSCH2OH, from 2.37 to 134.83 with a training "
            "RMSE that does not move at all.\n"
            "Pass the instance list that produced the points (a PointStore "
            "records it in meta['instances']), or refit with "
            "design_mode='nominal'."
        )
        if mode == "raise":
            raise InstanceKeyingError(message)
        logger.error("%s", message)
        warnings.warn(message, RuntimeWarning, stacklevel=4)
        return notes

    if not n_positions_checked:
        note = (
            "shared-mode instance keying is only PARTIALLY verified: no point "
            f"carried a usable {geom_name}, so every instance angle had to be "
            "taken on trust from its position in the list. A permutation that "
            "leaves the driven positions in place is undetectable this way, "
            "and it is not benign - on 1-butanol it takes the true full-grid "
            "RMSE from 0.376 to 24.20 kcal/mol, and on CH3CH2SSCH2OH from "
            "2.37 to 134.83, with the training RMSE essentially unchanged "
            "(DESIGN 5.2). Keep the geometries (a PointStore opened with "
            "load_geometries=True) to get the full check."
        )
        notes.append(note)
        logger.warning("%s", note)
    else:
        logger.info(
            "shared-mode instance keying fully verified against %s on %d "
            "point(s), %d position(s); worst disagreement %.2e deg",
            geom_name, n_points_checked, n_positions_checked, worst,
        )
    return notes


def build_fit_data(
    points: Sequence[SamplePoint],
    specs: Sequence[DihedralSpec],
    instances: Optional[Sequence[TorsionInstance]] = None,
    settings: Optional[FitSettings] = None,
) -> FitData:
    """Assemble :class:`FitData` from the driver's sample table.

    Points with ``ok=False``, with a missing energy or with missing angles are
    **excluded and counted** (``FitData.n_dropped``), never fitted as NaN.

    ``settings.design_mode``
        ``shared`` (default) needs ``instances`` and
        ``SamplePoint.angles_instances`` (``{instance index: angle}``);
        the column of a parameter set sums every instance carrying that
        quartet key.  ``nominal`` uses only the driven dihedrals.
    ``settings.angle_source``
        ``mm`` (default), ``ref`` or ``target``: which geometry the angles are
        measured on.  The series corrects ``E_MM``, so by default it is
        evaluated where ``E_MM`` was evaluated.

        In ``shared`` mode there is only **one** set of per-instance angles on
        a :class:`~parametrizani2.types.SamplePoint` -- ``angles_instances``,
        which ``mm.py`` measures on the MM-relaxed geometry.  So
        ``angle_source='ref'`` is served by re-measuring every instance on
        ``SamplePoint.geom_ref`` (and refused when that geometry is absent),
        and ``angle_source='target'`` is **refused**: only the ``d`` driven
        torsions have a requested value, the other instances have none.  Both
        used to be accepted and silently served the MM angles instead.

    In ``shared`` mode the instance list is **cross-checked against the
    data** before anything is fitted (``settings.verify_instance_keying``):
    ``angles_instances`` is keyed by position in a list the points do not
    carry, so a list of the right length but the wrong order silently
    mis-assigns every measured angle.  See
    :attr:`~parametrizani2.types.FitSettings.verify_instance_keying` for the
    measured consequences.
    """
    settings = settings or FitSettings()
    if settings.design_mode not in ("shared", "nominal"):
        raise ValueError(f"unknown design_mode {settings.design_mode!r}")
    if settings.angle_source not in ("mm", "ref", "target"):
        raise ValueError(f"unknown angle_source {settings.angle_source!r}")
    if settings.design_mode == "shared" and not instances:
        raise ValueError(
            "design_mode='shared' needs the TorsionInstance list; pass "
            "instances=..., or use design_mode='nominal'"
        )

    spec_keys = [s.quartet_key for s in specs]
    keying_notes: List[str] = []
    if settings.design_mode == "nominal":
        group_keys = spec_keys
        n_slots = len(specs)
    else:
        if settings.angle_source == "target":
            raise ValueError(
                "design_mode='shared' cannot use angle_source='target': only "
                f"the {len(specs)} driven torsion(s) have a requested angle, "
                f"while the design matrix needs one for each of the "
                f"{len(instances)} torsion instances. Use angle_source='mm' "
                "(the default) or 'ref', or design_mode='nominal'. (Before "
                "this was a hard error, 'target' was accepted and silently "
                "served the MM-measured instance angles.)"
            )
        group_keys = [inst.quartet_key for inst in instances]
        n_slots = len(instances)
        unknown = sorted(set(spec_keys) - set(group_keys))
        if unknown:
            raise ValueError(
                f"driven dihedral(s) {unknown} have no TorsionInstance; the "
                "instance list must contain every torsion that receives the "
                "fitted parameters, including the driven ones"
            )
        # only once the keys line up is it worth checking the positions.
        # ``ref`` does not read the position-keyed dict at all (it re-measures
        # from the instance list's own atom indices below), so it only needs
        # the driven torsions to be present in the list.
        if settings.angle_source == "ref":
            _verify_driven_instances_present(specs, instances, settings)
        else:
            keying_notes = _verify_instance_keying(
                points, specs, instances, settings
            )

    #: ``shared`` + ``angle_source='ref'``: the per-instance angles stored on
    #: the point were measured on the MM geometry, so they are re-measured on
    #: ``geom_ref`` here.  Keyed by ``(point_id, position)``.
    ref_instance_angles: Optional[Dict[int, np.ndarray]] = None
    if settings.design_mode == "shared" and settings.angle_source == "ref":
        ref_instance_angles = _instance_angles_on_reference(points, instances)

    dropped: Dict[str, int] = {}
    rows: List[np.ndarray] = []
    ref: List[float] = []
    mm: List[float] = []
    ids: List[int] = []
    #: each kept point's driven angles, for the CV fold key only.  The same
    #: source in both design modes (the nominal design's own angles), so a
    #: ``nominal`` and a ``shared`` fit of one point set share their folds.
    driven: List[Optional[np.ndarray]] = []

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    def driven_of(p: SamplePoint) -> Optional[np.ndarray]:
        source = {
            "mm": p.angles_mm,
            "ref": p.angles_ref,
            "target": p.target,
        }[settings.angle_source]
        if source is None:
            source = p.target
        if source is None or len(source) != len(specs):
            return None
        out = np.asarray(source, dtype=float)
        return out if np.all(np.isfinite(out)) else None

    for p in points:
        if not p.ok:
            drop(f"not ok: {p.reason or 'unspecified'}")
            continue
        if p.e_ref is None or p.e_mm is None:
            drop("missing energy")
            continue
        if not (math.isfinite(p.e_ref) and math.isfinite(p.e_mm)):
            drop("non-finite energy")
            continue
        slot = np.full(n_slots, np.nan)
        if settings.design_mode == "nominal":
            source = {
                "mm": p.angles_mm,
                "ref": p.angles_ref,
                "target": p.target,
            }[settings.angle_source]
            if source is None:
                source = p.target
            if source is None or len(source) != len(specs):
                drop("missing driven angles")
                continue
            slot[:] = np.asarray(source, dtype=float)
        elif ref_instance_angles is not None:
            row = ref_instance_angles.get(int(p.point_id))
            if row is None:
                drop("missing geom_ref for angle_source='ref'")
                continue
            if not np.all(np.isfinite(row)):
                drop("non-finite instance angle on geom_ref")
                continue
            slot[:] = row
        else:
            if not p.angles_instances:
                drop("missing angles_instances")
                continue
            ok = True
            for i in range(n_slots):
                val = p.angles_instances.get(i)
                if val is None or not math.isfinite(float(val)):
                    ok = False
                    break
                slot[i] = float(val)
            if not ok:
                drop("missing angles_instances")
                continue
        rows.append(slot)
        ref.append(float(p.e_ref))
        mm.append(float(p.e_mm))
        ids.append(int(p.point_id))
        driven.append(
            slot.copy() if settings.design_mode == "nominal" else driven_of(p)
        )

    if not rows:
        raise ValueError(
            f"no usable points: {dropped if dropped else 'the input was empty'}"
        )

    table = np.vstack(rows)
    blocks: Dict[str, List[np.ndarray]] = {}
    for i, key in enumerate(group_keys):
        blocks.setdefault(key, []).append(table[:, i])
    angles = {k: np.column_stack(v) for k, v in blocks.items()}

    types: Dict[str, Optional[Tuple[str, str, str, str]]] = {k: None for k in angles}
    for s in specs:
        if s.quartet_key not in types or types[s.quartet_key] is not None:
            continue
        if s.atom_types is None:
            continue
        # tied dihedrals may be spelled in either direction; store the
        # orientation that matches the canonical quartet key
        fwd = tuple(str(t) for t in s.atom_types)
        if "-".join(fwd) != s.quartet_key:
            fwd = tuple(reversed(fwd))
        types[s.quartet_key] = fwd  # type: ignore[assignment]

    data = FitData(
        angles=angles,
        e_ref=np.asarray(ref),
        e_mm=np.asarray(mm),
        weights=np.ones(len(ref)),
        atom_types=types,
        point_ids=np.asarray(ids, dtype=int),
        n_dropped=dropped,
        driven_keys=[k for k in dict.fromkeys(spec_keys) if k in angles],
        # all or nothing: a fold key that meant different things for
        # different points would still be order-free, but harder to reason
        # about; without it the key falls back to the angle blocks
        driven_angles=(
            np.vstack(driven) if all(r is not None for r in driven) else None
        ),
    )
    data.notes.extend(keying_notes)
    if dropped:
        total = sum(dropped.values())
        data.notes.append(f"excluded {total} unusable point(s): {dropped}")
        logger.warning("excluded %d unusable point(s): %s", total, dropped)
    return data


def _instance_angles_on_reference(
    points: Sequence[SamplePoint],
    instances: Sequence[TorsionInstance],
) -> Dict[int, np.ndarray]:
    """``{point_id: (n_instances,) angles}`` measured on ``geom_ref``.

    ``SamplePoint.angles_instances`` holds the angles of the **MM** geometry
    (``mm.py`` measures them there), so a ``shared`` fit with
    ``angle_source='ref'`` has to re-measure.  Measuring from
    ``TorsionInstance.indices`` is also the one path with no positional
    bookkeeping at all, so it cannot be mis-keyed.
    """
    from .topology import measure_dihedrals  # local: keeps the import graph flat

    quartets = [tuple(int(i) for i in inst.indices) for inst in instances]
    need = (max((max(q) for q in quartets), default=-1)) + 1
    out: Dict[int, np.ndarray] = {}
    n_missing = 0
    for p in points:
        if not p.ok:
            continue
        geom = p.geom_ref
        if geom is None:
            n_missing += 1
            continue
        arr = np.asarray(geom, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            n_missing += 1
            continue
        if arr.shape[0] < need:
            raise ValueError(
                f"angle_source='ref' in shared mode: point {p.point_id}'s "
                f"geom_ref has {arr.shape[0]} atoms but the TorsionInstance "
                f"list addresses atom {need - 1}; this list is not this "
                "molecule's"
            )
        out[int(p.point_id)] = np.asarray(
            measure_dihedrals(arr, quartets), dtype=float
        )
    if not out:
        raise ValueError(
            "design_mode='shared' with angle_source='ref' needs "
            "SamplePoint.geom_ref: the stored angles_instances were measured "
            "on the MM geometry, so the reference-geometry instance angles "
            "have to be re-measured and no point carries a usable geom_ref. "
            "Keep the geometries (a PointStore opened with "
            "load_geometries=True), or use angle_source='mm' (the default) or "
            "design_mode='nominal'. (Before this was a hard error, "
            "angle_source='ref' silently used the MM angles.)"
        )
    if n_missing:
        logger.warning(
            "angle_source='ref' in shared mode: %d usable point(s) carry no "
            "geom_ref and were excluded; their instance angles could not be "
            "measured on the reference geometry", n_missing,
        )
    return out


# ==========================================================================
# 3. pre-processing: wrap, de-duplicate, cap, weight
# ==========================================================================


def compute_weights(data: FitData, settings: FitSettings) -> np.ndarray:
    """Per-point weights.

    ``uniform`` (default)
        all ones.
    ``boltzmann``
        ``w = exp(-(E_ref - min E_ref) / kT)`` with ``kT = 0.593`` kcal/mol
        (298.15 K) by default.  High-energy points still contribute, but
        little.

    The weighted least-squares rows are scaled by ``sqrt(w)``
    (:func:`solve_lls`).
    """
    n = data.n_points
    if settings.weight_mode == "uniform":
        return np.ones(n)
    if settings.weight_mode == "boltzmann":
        if settings.kT <= 0:
            raise ValueError(f"kT must be positive, got {settings.kT}")
        rel = data.e_ref - np.min(data.e_ref)
        return np.exp(-rel / settings.kT)
    raise ValueError(f"unknown weight_mode {settings.weight_mode!r}")


def preprocess(data: FitData, settings: FitSettings) -> FitData:
    """Validate, wrap, drop capped points, de-duplicate, then weight.

    Order matters and is deliberate: the energy cap and the periodic
    de-duplication both change which points exist, so the weights (and the
    Boltzmann reference minimum) are computed last, on the surviving set.

    Raises
    ------
    ValueError
        On non-finite energies or angles, or when nothing survives.
    """
    if data.n_points == 0:
        raise ValueError("no points to fit")
    if not np.all(np.isfinite(data.e_ref)):
        raise ValueError("e_ref contains non-finite values; failed points must be "
                         "excluded (SamplePoint.ok=False), never fitted as NaN")
    if not np.all(np.isfinite(data.e_mm)):
        raise ValueError("e_mm contains non-finite values")
    for key, block in data.angles.items():
        if not np.all(np.isfinite(block)):
            raise ValueError(f"angle block {key!r} contains non-finite values")

    out = FitData(
        angles={k: wrap_deg(v) for k, v in data.angles.items()},
        e_ref=data.e_ref.copy(),
        e_mm=data.e_mm.copy(),
        weights=data.weights.copy(),
        atom_types=dict(data.atom_types),
        point_ids=None if data.point_ids is None else data.point_ids.copy(),
        n_dropped=dict(data.n_dropped),
        notes=list(data.notes),
        driven_keys=list(data.driven_keys),
        driven_angles=(None if data.driven_angles is None
                       else wrap_deg(data.driven_angles)),
    )

    # --- energy cap ---------------------------------------------------
    if settings.energy_cap is not None:
        rel = out.e_ref - np.min(out.e_ref)
        keep = np.flatnonzero(rel <= settings.energy_cap + 1e-12)
        n_cut = out.n_points - keep.size
        if keep.size == 0:
            raise ValueError(
                f"energy_cap={settings.energy_cap} dropped every point"
            )
        if n_cut:
            out = out.take(keep)
            out.n_dropped["energy_cap"] = out.n_dropped.get("energy_cap", 0) + n_cut
            out.notes.append(
                f"energy_cap={settings.energy_cap} kcal/mol dropped {n_cut} point(s)"
            )
            logger.info("energy_cap dropped %d point(s)", n_cut)

    # --- periodic de-duplication --------------------------------------
    if settings.dedup_mode not in ("first", "mean", "off"):
        raise ValueError(f"unknown dedup_mode {settings.dedup_mode!r}")
    if settings.dedup_mode != "off" and out.n_points > 1:
        groups = _duplicate_groups(out.all_angles, settings.dedup_tol_deg)
        n_dup = sum(len(g) - 1 for g in groups)
        if n_dup:
            keep = [g[0] for g in groups]
            if settings.dedup_mode == "mean":
                ref = np.array([np.mean(out.e_ref[g]) for g in groups])
                mm = np.array([np.mean(out.e_mm[g]) for g in groups])
                out = out.take(keep)
                out.e_ref = ref
                out.e_mm = mm
            else:
                out = out.take(keep)
            out.n_dropped["periodic_duplicate"] = (
                out.n_dropped.get("periodic_duplicate", 0) + n_dup
            )
            msg = (
                f"collapsed {n_dup} periodic duplicate point(s) "
                f"(dedup_tol_deg={settings.dedup_tol_deg}, mode="
                f"{settings.dedup_mode}); -180 and +180 are the same grid node"
            )
            out.notes.append(msg)
            logger.warning("%s", msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    # --- weights -------------------------------------------------------
    out.weights = compute_weights(out, settings)
    return out


def _duplicate_groups(rows: np.ndarray, tol_deg: float) -> List[List[int]]:
    """Indices grouped by identical (within ``tol_deg``) wrapped angle rows.

    Groups keep input order, and so does the list of groups, so the result is
    deterministic.

    The bucket key is **periodic at the seam**.  ``wrap_deg`` puts everything
    in ``[-180, 180)``, so exactly ``+180`` and exactly ``-180`` already
    collapse; but a value a hair *below* ``+180`` and one a hair *above*
    ``-180`` are within ``tol_deg`` of each other on the circle while being
    almost 360 apart numerically, and rounding alone would keep them apart.
    Anything within ``tol_deg`` of the seam is therefore snapped to ``-180``
    first, so "never double-counted" holds on the whole circle and not just at
    the two exact names of the node.
    """
    if rows.shape[1] == 0:
        return [[i] for i in range(rows.shape[0])]
    tol = max(float(tol_deg), 1e-12)
    rows = np.where(rows > 180.0 - tol, -180.0, rows)
    keyed = np.round(rows / tol).astype(np.int64)
    seen: Dict[bytes, int] = {}
    groups: List[List[int]] = []
    for i in range(keyed.shape[0]):
        k = keyed[i].tobytes()
        if k in seen:
            groups[seen[k]].append(i)
        else:
            seen[k] = len(groups)
            groups.append([i])
    return groups


# ==========================================================================
# 4. model selection
# ==========================================================================


def _resolve_periodicities(settings: FitSettings) -> Tuple[int, ...]:
    """Periodicity set of a fit.

    ``FitSettings.periodicities`` wins, except that a named basis
    (``gaff``/``hopkins``) supplies its own set when ``periodicities`` is still
    at the dataclass default, so ``FitSettings(basis="hopkins")`` does what it
    looks like it does.
    """
    if settings.basis in ("gaff", "hopkins"):
        if tuple(settings.periodicities) == tuple(GAFF_PERIODICITIES):
            return basis_periodicities(settings.basis)
    if not settings.periodicities:
        raise ValueError("no periodicities given")
    return tuple(int(n) for n in settings.periodicities)


def term_ladders(
    keys: Sequence[str], settings: FitSettings
) -> Dict[str, Tuple[Tuple[int, ...], ...]]:
    """Nested candidate term sets for every parameter set."""
    periodicities = _resolve_periodicities(settings)
    ladder = nested_term_sequences(periodicities, settings.term_priority)
    return {k: ladder for k in keys}


def _build_basis(term_sets: Mapping[str, Sequence[int]], settings: FitSettings) -> TorsionBasis:
    return TorsionBasis.fourier(
        {k: tuple(v) for k, v in term_sets.items()},
        phase_mode=settings.phase_mode,
        global_constant=settings.global_constant,
    )


#: Resolution (degrees) at which a driven angle identifies a point in the CV
#: fold key.  Far below any real spacing between sampled points and far above
#: the noise of measuring the same geometry twice; a pair closer than this is a
#: duplicate the de-duplication would collapse anyway.
FOLD_KEY_RESOLUTION_DEG = 1.0e-6

_SM64_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SM64_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_M2 = np.uint64(0x94D049BB133111EB)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64's output function, vectorised over a ``uint64`` array.

    Integer arithmetic only, wrapping modulo 2**64 by definition, so the hash
    is the same on every platform and every NumPy -- unlike Python's
    ``hash()``, which is salted per process for strings and bytes.
    """
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + _SM64_GAMMA
        z = (z ^ (z >> np.uint64(30))) * _SM64_M1
        z = (z ^ (z >> np.uint64(27))) * _SM64_M2
        return z ^ (z >> np.uint64(31))


def _seam_wrapped(angles: np.ndarray) -> np.ndarray:
    """``wrap_deg``, with anything within the key resolution of +180 at -180.

    The same seam rule as :func:`_duplicate_groups`: -180 and +180 are one
    node, and so are values a hair either side of the cut.
    """
    w = wrap_deg(np.asarray(angles, dtype=float))
    return np.where(w > 180.0 - FOLD_KEY_RESOLUTION_DEG, -180.0, w)


def _fold_key_angles(data: FitData) -> np.ndarray:
    """The angles that identify each point for the fold key, ``(n, m)``.

    ``FitData.driven_angles`` when recorded -- the driven dihedrals in the
    order they were specified, which is a property of the request and not of
    the atom numbering.  Otherwise the driven parameter sets' angle blocks
    (every set if none is marked driven), in sorted key order with each
    block's instances sorted within the row: the design matrix sums a block
    over its instances, so their order is not information the fit uses, and
    keying on it would make the folds depend on how the atoms are numbered.
    """
    if data.driven_angles is not None:
        return _seam_wrapped(data.driven_angles)
    keys = [k for k in dict.fromkeys(data.driven_keys) if k in data.angles]
    keys = sorted(keys or data.angles)
    if not keys:
        return np.zeros((data.n_points, 0))
    return np.hstack(
        [np.sort(_seam_wrapped(data.angles[k]), axis=1) for k in keys]
    )


def _fold_order(data: FitData, settings: FitSettings) -> np.ndarray:
    """The points of ``data`` in fold order: a function of the points only.

    **Audit items 5 and 13 (A-P3, S-P3, finding 19b).**  The folds used to be
    ``default_rng(random_state).permutation(n)`` over row *positions*, so the
    same points stored in a different order fell into different folds, the
    greedy term search selected different terms on them, and ``ridge_auto``
    -- deterministic given the term set -- then selected a different penalty:
    2 of 10 row orders gave butane no penalty at all and 4 of 10 acetanilide.

    Now every point gets a 64-bit key from its own driven angles
    (:func:`_fold_key_angles`, wrapped and rounded to
    :data:`FOLD_KEY_RESOLUTION_DEG`), hashed with SplitMix64 and salted with
    ``random_state``.  Sorting on that key gives an order that any permutation
    of the same points reproduces, and that a different ``random_state``
    reshuffles; :func:`_fold_indices` cuts it into ``n_folds`` contiguous,
    equally sized folds exactly as it used to cut the random permutation, so
    fold sizes are balanced and the scheme is otherwise unchanged.

    Points whose key collides -- the same driven angles, e.g. two
    conformations at one grid node -- are ordered by their full-precision
    content: the driven angles, ``e_ref``, ``e_mm``, the weight, then every
    angle block (sorted within the row).  They end up adjacent, which keeps a
    near-duplicate pair on one side of a fold boundary more often than a
    random split would, and never makes a fold empty or unbalanced.  Only rows
    identical in everything the design matrix and the target see can still
    tie, and those are interchangeable (``np.lexsort`` is stable).
    """
    n = data.n_points
    if n == 0:
        return np.zeros(0, dtype=int)
    key = _fold_key_angles(data)
    seed = 0 if settings.random_state is None else int(settings.random_state)
    h = _splitmix64(np.full(n, seed & 0xFFFFFFFFFFFFFFFF, dtype=np.uint64))
    if key.shape[1]:
        q = np.round(key / FOLD_KEY_RESOLUTION_DEG).astype(np.int64)
        for j in range(q.shape[1]):
            h = _splitmix64(h ^ np.ascontiguousarray(q[:, j]).view(np.uint64))
    # most significant first; np.lexsort wants it last
    significance: List[np.ndarray] = [h]
    significance += [key[:, j] for j in range(key.shape[1])]
    significance += [data.e_ref, data.e_mm, data.weights]
    for k in sorted(data.angles):
        block = np.sort(_seam_wrapped(data.angles[k]), axis=1)
        significance += [block[:, j] for j in range(block.shape[1])]
    return np.lexsort(tuple(reversed(significance)))


def _fold_indices(
    data: FitData, settings: FitSettings
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Train/test splits for the requested model-selection scheme.

    Keyed on the points (:func:`_fold_order`), never on their row positions:
    a permutation of ``data``'s rows permutes the returned indices with it and
    leaves every fold's *set of points* unchanged.
    """
    n = data.n_points
    order = _fold_order(data, settings)
    if settings.model_selection == "holdout":
        n_test = max(1, int(round(settings.holdout_frac * n)))
        test = order[:n_test]
        train = order[n_test:]
        return [(np.sort(train), np.sort(test))]
    k = int(settings.n_folds)
    if k < 2:
        raise ValueError(f"n_folds must be >= 2, got {k}")
    k = min(k, n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((np.sort(train), np.sort(test)))
    return out


def cv_rmse(
    data: FitData,
    term_sets: Mapping[str, Sequence[int]],
    settings: FitSettings,
    ridge: float = 0.0,
) -> float:
    """Cross-validated RMSE of one candidate model.

    ``k = 5`` folds by default (``FitSettings.n_folds``), assigned from a hash
    of each point's own driven angles salted with ``random_state``
    (:func:`_fold_order`), so the score does not depend on the order the
    points are stored in; ``model_selection="holdout"`` holds out the first
    ``holdout_frac`` of the same order.  The score is the
    weight-consistent RMSE on held-out points,
    ``sqrt(sum(w r^2) / sum(w))``, so it reduces to the plain RMSE with
    uniform weights.

    A fold whose training set has fewer points than parameters scores
    ``inf``: an underdetermined candidate is never selected silently.

    ``ridge`` is the penalty to fit each fold with.  **It defaults to 0.0,
    which is what the term search uses**, so model selection is unchanged by
    its existence.  The reason it exists is audit finding G 3.8: with
    ``ridge_auto`` on, the final fit is penalised and the CV score was not, so
    ``rmse_train`` and ``rmse_cv`` described *different models* -- visibly, as
    a CV score better than the training score, which cannot happen for one
    model.  :func:`fit` now re-scores the selected model at the penalty it
    actually used and reports that as ``rmse_cv``, keeping the unpenalised
    value as ``rmse_cv_unridged``.
    """
    basis = _build_basis(term_sets, settings)
    A = basis.design_matrix(data.angles)
    y = data.delta
    sq = 0.0
    wsum = 0.0
    for train, test in _fold_indices(data, settings):
        if train.size < A.shape[1]:
            return float("inf")
        sol = solve_lls(
            A[train],
            y[train],
            data.weights[train],
            rcond=settings.rcond,
            labels=basis.labels,
            cond_warn=settings.cond_warn,
            ridge=float(ridge),
            on_rank_deficient="warn",
            quiet=True,
            context="cv",
        )
        resid = y[test] - A[test] @ sol.coeffs
        wt = data.weights[test]
        sq += float(np.sum(wt * resid * resid))
        wsum += float(np.sum(wt))
    if wsum <= 0:
        return float("inf")
    return math.sqrt(sq / wsum)


def training_rmse(
    data: FitData,
    term_sets: Mapping[str, Sequence[int]],
    settings: FitSettings,
) -> float:
    """Weighted training RMSE of one candidate model.

    Kept public because it is the quantity v1 selected on, and the tests
    compare it with :func:`cv_rmse`: training RMSE decreases monotonically
    along a nested ladder, so selecting on it always picks the largest term
    set.  It is not used for model selection unless
    ``model_selection="fixed"``.
    """
    basis = _build_basis(term_sets, settings)
    A = basis.design_matrix(data.angles)
    y = data.delta
    sol = solve_lls(
        A, y, data.weights, rcond=settings.rcond, labels=basis.labels,
        cond_warn=settings.cond_warn, quiet=True, context="train",
    )
    resid = y - A @ sol.coeffs
    return float(np.sqrt(np.sum(data.weights * resid ** 2) / np.sum(data.weights)))


def _canonical_scan_order(data: FitData) -> List[str]:
    """Parameter-set keys in the order model selection must visit them.

    Driven sets first, spectators after, each group sorted.  See
    :func:`select_term_sets` for why the order is part of the answer.
    """
    keys = list(data.angles)
    driven = sorted(k for k in dict.fromkeys(data.driven_keys) if k in keys)
    rest = sorted(k for k in keys if k not in set(driven))
    return driven + rest


def select_term_sets(
    data: FitData,
    settings: FitSettings,
    *,
    score: Optional[str] = None,
) -> Tuple[Dict[str, Tuple[int, ...]], float, List[Tuple[Dict[str, Tuple[int, ...]], float]]]:
    """Choose the term set of every parameter set.

    The run-sequence idea of the Rotational Profiler is kept -- nested term
    sets, grown one term at a time -- but applied **per parameter set** and
    scored by **cross-validated** RMSE instead of training RMSE.  v1 always
    took the largest term set by index, regardless of RMSE; that is
    reproduced only in ``basis="v1"`` mode.

    ``FitSettings.term_search``

    ``greedy`` (default)
        forward stepwise: each round tries adding **every** periodicity still
        missing from **every** parameter set, and accepts the single addition
        that improves the score most, until nothing improves it by more than
        ``cv_tol``.  Costs ``O((d*|N|)^2 / 2)`` scored fits in the worst case,
        a few hundred tiny least-squares solves for ``d <= 3``.
    ``ladder``
        the cheap pre-ordered variant: climb the nested ladders of
        :func:`~parametrizani2.basis.nested_term_sequences` one rung at a
        time (``O(d*L)`` fits).  **Caveat**: because the ladder order is
        fixed, a periodicity that does not help on its own blocks the ones
        behind it -- on a clean 3-fold profile the step ``(3,) -> (1,3)``
        buys nothing, the climb stops, and ``n = 2`` is never tried.  That is
        why ``greedy`` is the default.
    ``exhaustive``
        every combination of ladder levels (``L**d`` fits).
    ``none``
        no search: keep the full periodicity set.

    Tie-breaking is **canonical**, not positional
    ---------------------------------------------
    Every search accepts a candidate only when it beats the incumbent by more
    than ``cv_tol``, so when two candidates score equally -- which happens
    whenever two parameter sets have *aliased* design columns, and a methyl's
    three instances make its ``cos(3 phi)`` column proportional to the driven
    quartet's -- the **first one visited wins**.  The visit order is therefore
    part of the answer, and it used to be the order the keys happened to sit
    in ``FitData.angles``: in ``shared`` mode that is the order of the
    ``TorsionInstance`` list, i.e. a function of the input atom numbering.
    Relabelling the atoms of the same molecule moved whole terms between
    quartets (measured on n-butane: the driven ``c3-c3-c3-c3`` set came out
    empty and 0.25 kcal/mol of its ``n = 1`` amplitude appeared on
    ``c3-c3-c3-hc`` instead), so the exported frcmod was a different force
    field for the same training energy.

    The order is now ``FitData.driven_keys`` first and the spectator sets
    after, each group sorted.  Both halves matter: *sorted* makes it
    independent of the atom numbering, and *driven first* puts an aliased
    amplitude on the torsion the caller asked to parameterize instead of on a
    spectator hydrogen quartet (with ``cv_tol = 0.05`` on 1-butanol, scanning
    in plain alphabetical order gave the methyl's ``c3-c3-c3-h1`` the terms
    that belong to the driven ``c3-c3-c3-oh`` and cost 0.003 kcal/mol of
    full-grid RMSE).  The *column* order is still ``FitData.angles``'s, so
    coefficients, labels, rank and condition number are untouched.

    Returns
    -------
    (term_sets, score, trace)
    """
    ladders = term_ladders(data.keys, settings)
    keys = list(data.keys)                   # column order: the caller's
    scan = _canonical_scan_order(data)       # decision order: canonical
    periodicities = _resolve_periodicities(settings)
    scorer = {
        "kfold": cv_rmse,
        "holdout": cv_rmse,
        "fixed": training_rmse,
    }.get(score or settings.model_selection)
    if scorer is None:
        raise ValueError(f"unknown model_selection {settings.model_selection!r}")
    if settings.term_search not in ("greedy", "ladder", "exhaustive", "none"):
        raise ValueError(f"unknown term_search {settings.term_search!r}")

    trace: List[Tuple[Dict[str, Tuple[int, ...]], float]] = []
    tol = float(settings.cv_tol)

    if settings.term_search == "none" or settings.model_selection == "fixed":
        full = {k: ladders[k][-1] for k in keys}
        s = scorer(data, full, settings)
        trace.append((dict(full), s))
        return full, s, trace

    if settings.term_search == "exhaustive":
        import itertools

        best: Optional[Dict[str, Tuple[int, ...]]] = None
        best_score = float("inf")
        for combo in itertools.product(*[range(len(ladders[k])) for k in scan]):
            level_of = dict(zip(scan, combo))
            cand = {k: ladders[k][level_of[k]] for k in keys}
            s = scorer(data, cand, settings)
            trace.append((dict(cand), s))
            if s < best_score:
                best, best_score = dict(cand), s
        if best is None:
            raise ValueError("no candidate model could be scored")
        return best, best_score, trace

    if settings.term_search == "ladder":
        level = {k: 0 for k in keys}
        current = {k: ladders[k][0] for k in keys}
        best_score = scorer(data, current, settings)
        trace.append((dict(current), best_score))
        while True:
            best_key: Optional[str] = None
            best_cand_score = best_score
            for k in scan:
                if level[k] + 1 >= len(ladders[k]):
                    continue
                cand = dict(current)
                cand[k] = ladders[k][level[k] + 1]
                s = scorer(data, cand, settings)
                trace.append((dict(cand), s))
                if s < best_cand_score - tol:
                    best_cand_score = s
                    best_key = k
            if best_key is None:
                return current, best_score, trace
            level[best_key] += 1
            current[best_key] = ladders[best_key][level[best_key]]
            best_score = best_cand_score

    # forward stepwise ("greedy", the default)
    if settings.global_constant:
        current = {k: () for k in keys}       # constant only: no correction
    else:
        first = ladders[keys[0]][0]
        current = {k: first for k in keys}    # an empty basis is not solvable
    best_score = scorer(data, current, settings)
    trace.append((dict(current), best_score))
    while True:
        best_step: Optional[Tuple[str, int]] = None
        best_cand_score = best_score
        for k in scan:
            for n in periodicities:
                if n in current[k]:
                    continue
                cand = dict(current)
                cand[k] = tuple(sorted(current[k] + (n,)))
                s = scorer(data, cand, settings)
                trace.append((dict(cand), s))
                if s < best_cand_score - tol:
                    best_cand_score = s
                    best_step = (k, n)
        if best_step is None:
            return current, best_score, trace
        k, n = best_step
        current[k] = tuple(sorted(current[k] + (n,)))
        best_score = best_cand_score


# ==========================================================================
# 5. the fit
# ==========================================================================


def fit(
    data: FitData,
    settings: Optional[FitSettings] = None,
    *,
    specs: Optional[Sequence[DihedralSpec]] = None,
) -> FitResult:
    """Fit the torsion correction on the full d-dimensional surface.

    Returns a :class:`~parametrizani2.types.FitResult` carrying the fitted
    parameter sets (already in AMBER conventions, ``PK >= 0``), the global
    constant, the training and cross-validated RMSE, the rank and condition
    number of the design matrix, the labels of any dependent columns, and
    every warning that was raised.

    Nothing fails silently: non-finite input raises, rank deficiency warns
    (or raises with ``FitSettings.on_rank_deficient="raise"``), and dropped
    points are counted in ``FitResult.n_dropped``.
    """
    settings = settings or FitSettings()
    if settings.basis == "v1":
        return _fit_v1_from_data(data, settings)

    stored = preprocess(data, settings)
    # Everything below runs on the points in fold order (`_fold_order`), not
    # in the order they were handed in.  The folds alone already make the
    # term search, the penalty and the parameters a function of the point
    # set; solving on one canonical order as well makes them bit-identical
    # under any permutation of the input, instead of equal to solver noise,
    # given a BLAS that returns the same bits for the same input
    # (Accelerate, OpenBLAS). MKL may not: on the conda stack on Linux the
    # results agreed to about 1e-11 (CI, 2026-12-10).
    # Per-point outputs (`residuals`, `fitted`) are mapped back to the
    # caller's order at the end.
    order = _fold_order(stored, settings)
    restore = np.empty_like(order)
    restore[order] = np.arange(order.size)
    prepared = stored.take(order)
    term_sets, sel_score, trace = select_term_sets(prepared, settings)

    basis = _build_basis(term_sets, settings)
    A = basis.design_matrix(prepared.angles)
    y = prepared.delta

    def _solve(lam: float, quiet: bool = False) -> SolveResult:
        return solve_lls(
            A,
            y,
            prepared.weights,
            rcond=settings.rcond,
            labels=basis.labels,
            cond_warn=settings.cond_warn,
            ridge=lam,
            on_rank_deficient=settings.on_rank_deficient,
            quiet=quiet,
            context="final fit",
        )

    def _sets(coeffs: np.ndarray) -> Dict[str, ParameterSet]:
        """Exported parameter sets for a coefficient vector (probe only)."""
        out: Dict[str, ParameterSet] = {}
        for key in term_sets:
            cos_c: Dict[int, float] = {}
            sin_c: Dict[int, float] = {}
            for j in basis.indices_for(key):
                col = basis.columns[j]
                if col.kind == "cos":
                    cos_c[col.periodicity] = float(coeffs[j])
                elif col.kind == "sin":
                    sin_c[col.periodicity] = float(coeffs[j])
            out[key] = ParameterSet(
                quartet_key=key,
                atom_types=prepared.atom_types.get(key),
                terms=amber_terms_from_coefficients(
                    cos_c, sin_c, pk_tol=settings.export_pk_tol,
                    idivf=settings.idivf,
                ),
                cos_coeffs=cos_c,
                sin_coeffs=sin_c,
            )
        return out

    # NOT quiet: this is the real solve, and its rank / conditioning /
    # too-few-points diagnostics are about the data and must reach the user
    # whether or not a penalty is later selected.  Only the escalation trials
    # below are silenced, to avoid narrating the search.
    sol = _solve(settings.ridge, quiet=False)
    ridge_used = float(settings.ridge)
    ridge_note = ""
    ridge_failed = False

    # --- escalate the penalty only as far as integrability requires --------
    #
    # The exported amplitudes, not the residual, decide whether a force field
    # can be used.  So the rule is: keep the least regularization that brings
    # the cancellation ratio under its threshold.  A fixed lambda cannot work
    # -- the value needed is 1e-6 / 1e-4 / 1e-3 on butane / 1-butanol /
    # CH3CH2SSCH2OH -- and over-regularizing costs accuracy for nothing.
    if settings.ridge_auto and settings.design_mode == "shared":
        probe = _cancellation_diagnostics(
            _sets(sol.coeffs), A @ sol.coeffs, settings,
            quiet=True,
        )
        if probe["cancellation_ratio"] > settings.cancellation_warn:
            start = probe["cancellation_ratio"]
            tried: List[Tuple[float, float]] = []
            for lam in settings.ridge_ladder:
                if lam <= ridge_used:
                    continue
                trial = _solve(lam, quiet=True)
                tp = _cancellation_diagnostics(
                    _sets(trial.coeffs),
                    A @ trial.coeffs, settings, quiet=True,
                )
                tried.append((float(lam), float(tp["cancellation_ratio"])))
                if tp["cancellation_ratio"] <= settings.cancellation_warn:
                    sol, ridge_used = trial, float(lam)
                    ridge_note = (
                        f"ridge={lam:g} was selected automatically: the "
                        f"unregularized shared fit had a cancellation ratio of "
                        f"{start:.0f} (not integrable) and this is the smallest "
                        f"penalty on the ladder bringing it to "
                        f"{tp['cancellation_ratio']:.2f}. The degenerate "
                        "directions of a shared design matrix carry no signal, "
                        "so this selects the minimum-norm member of a family "
                        "the data cannot distinguish - the only member that "
                        "transfers. Set ridge_auto=False to disable"
                    )
                    break
            else:
                # Audit item 5 (G): this used to be logged at INFO and the
                # unregularised fit shipped -- max|PK| = 3.2e7 kcal/mol on
                # guaiacol at 3 of 6 budgets -- with nothing louder than one
                # line among the FitResult warnings.  It is now a
                # RuntimeWarning, the channel the cancellation check uses, and
                # a field (`FitResult.ridge_failed`) a caller can test.  What
                # ships is unchanged: the fit at the starting penalty.
                ridge_failed = True
                best = min(tried, key=lambda t: t[1]) if tried else None
                ridge_note = (
                    f"ridge_auto could not make this fit integrable: the "
                    f"cancellation ratio is {start:.0f} and no penalty on "
                    f"ridge_ladder brought it under "
                    f"{settings.cancellation_warn:g}"
                    + (f" (the best rung, ridge={best[0]:g}, reached "
                       f"{best[1]:.1f})" if best is not None else
                       " (the ladder has no rung above the starting penalty)")
                    + f". RIDGE FAILED: this fit ships UNREGULARISED at "
                    f"ridge={ridge_used:g}, with the cancellation the penalty "
                    "exists to remove; FitResult.ridge_failed is True. Do not "
                    "run dynamics with this export"
                )
        if ridge_failed:
            logger.warning("%s", ridge_note)
            warnings.warn(ridge_note, RuntimeWarning, stacklevel=2)
        elif ridge_note:
            logger.info("%s", ridge_note)

    corr = A @ sol.coeffs
    resid = y - corr
    rmse_train = float(np.sqrt(np.mean(resid ** 2)))
    rmse_w = float(
        np.sqrt(np.sum(prepared.weights * resid ** 2) / np.sum(prepared.weights))
    )

    const_idx = basis.constant_index
    constant = float(sol.coeffs[const_idx]) if const_idx is not None else 0.0

    parameter_sets: Dict[str, ParameterSet] = {}
    for key in term_sets:
        # a parameter set the search emptied is reported with no terms rather
        # than omitted, so the caller always sees every quartet it asked for
        cos_c: Dict[int, float] = {}
        sin_c: Dict[int, float] = {}
        for j in basis.indices_for(key):
            col = basis.columns[j]
            if col.kind == "cos":
                cos_c[col.periodicity] = float(sol.coeffs[j])
            elif col.kind == "sin":
                sin_c[col.periodicity] = float(sol.coeffs[j])
        terms = amber_terms_from_coefficients(
            cos_c, sin_c, pk_tol=settings.export_pk_tol, idivf=settings.idivf
        )
        parameter_sets[key] = ParameterSet(
            quartet_key=key,
            atom_types=prepared.atom_types.get(key),
            terms=terms,
            cos_coeffs=cos_c,
            sin_coeffs=sin_c,
        )

    messages = list(prepared.notes) + list(sol.messages)
    if not any(ps.terms for ps in parameter_sets.values()):
        msg = (
            "the selected model has NO torsion terms at all: the data did not "
            f"support a single one ({prepared.n_points} point(s), "
            f"model_selection={settings.model_selection!r}, "
            f"cv_tol={settings.cv_tol}).  Only the energy offset was fitted; "
            "there is nothing to export"
        )
        messages.append(msg)
        logger.warning("%s", msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    if ridge_note:
        messages.append(ridge_note)
    cancel = _cancellation_diagnostics(parameter_sets, corr, settings)
    messages.extend(cancel["messages"])

    rmse_cv = sel_score if settings.model_selection != "fixed" else None
    if rmse_cv is not None and not math.isfinite(rmse_cv):
        messages.append(
            "cross-validation could not score the selected model (too few points); "
            "rmse_cv is not reported"
        )
        rmse_cv = None

    # Audit finding G 3.8: `rmse_train` and `rmse_cv` must describe the SAME
    # model.  `sel_score` is the term search's score, computed with no penalty
    # (that is what selects the model, and changing it would move every
    # published term set), while the final fit above was solved at
    # `ridge_used`.  With `ridge_auto` on, the two therefore described
    # different models -- which showed up as a CV score *better* than the
    # training score, impossible for one model and measured on four of this
    # project's own runs.  So when a penalty was actually applied, the
    # selected model is re-scored at that penalty and the unpenalised value is
    # kept beside it, labelled.
    rmse_cv_unridged = rmse_cv
    if (
        rmse_cv is not None
        and ridge_used > 0.0
        and settings.model_selection != "fixed"
    ):
        try:
            rescored = cv_rmse(prepared, term_sets, settings, ridge=ridge_used)
        except Exception as exc:  # noqa: BLE001
            messages.append(
                f"could not re-score the CV at ridge={ridge_used:g} ({exc}); "
                "rmse_cv is the unpenalised score and is NOT comparable with "
                "rmse_train"
            )
        else:
            if math.isfinite(rescored):
                rmse_cv = float(rescored)
            else:
                messages.append(
                    f"the CV re-score at ridge={ridge_used:g} was not finite; "
                    "rmse_cv is the unpenalised score and is NOT comparable "
                    "with rmse_train"
                )

    return FitResult(
        parameter_sets=parameter_sets,
        constant=constant,
        rmse_train=rmse_train,
        rmse_cv=rmse_cv,
        rmse_cv_unridged=rmse_cv_unridged,
        n_points=prepared.n_points,
        n_params=basis.n_columns,
        rank=sol.rank,
        condition_number=sol.condition_number,
        rank_deficient=sol.rank_deficient,
        warnings=messages,
        term_sets={k: list(v) for k, v in term_sets.items()},
        residuals=resid[restore],
        settings=settings,
        coefficients=sol.coeffs,
        column_labels=basis.labels,
        dependent_columns=sol.dependent_labels,
        fitted=(prepared.e_mm + corr)[restore],
        rmse_train_weighted=rmse_w,
        n_dropped=dict(prepared.n_dropped),
        selection_trace=trace,
        instances_per_set={
            k: int(block.shape[1]) for k, block in prepared.angles.items()
        },
        sum_abs_pk=cancel["sum_abs_pk"],
        max_abs_pk=cancel["max_abs_pk"],
        correction_range=cancel["correction_range"],
        cancellation_ratio=cancel["cancellation_ratio"],
        ridge_used=ridge_used,
        ridge_failed=ridge_failed,
    )


def _canonical_type_key(ps: ParameterSet) -> str:
    """The reversal-invariant identity of the torsion type a set is written for.

    ``ParameterSet.atom_types`` when present -- it is what the frcmod writes
    (``topology._parameter_set_atom_types``) and therefore what AMBER matches
    torsions on -- otherwise ``quartet_key``.  Either way ``a-b-c-d`` and
    ``d-c-b-a`` are one type, exactly as :attr:`DihedralSpec.quartet_key` and
    ``topology.canonical_quartet_key`` define it.  A key that is not a
    four-part quartet is returned unchanged.
    """
    if ps.atom_types is not None and len(ps.atom_types) == 4:
        parts = [str(t).strip() for t in ps.atom_types]
    else:
        parts = [p.strip() for p in str(ps.quartet_key).split("-")]
    if len(parts) != 4:
        return str(ps.quartet_key)
    fwd = "-".join(parts)
    rev = "-".join(reversed(parts))
    return min(fwd, rev)


def canonical_torsion_series(
    parameter_sets: Mapping[str, ParameterSet],
) -> Dict[Tuple[str, int], Tuple[complex, int]]:
    """Each torsion type's series, written in the one form the potential allows.

    The AMBER torsion energy of a type quartet is

        sum_t (PK_t / IDIVF_t) * (1 + cos(n_t phi - PHASE_t))

    and, up to a constant, every term with the same ``|n|`` collapses into one
    cosine: ``sum_t (PK_t/IDIVF_t) cos(n phi - PHASE_t) = |Z_n| cos(n phi -
    arg Z_n)`` with the phasor

        Z_n = sum_t (PK_t / IDIVF_t) * exp(i PHASE_t).

    ``cos(n phi)`` for distinct ``n`` are linearly independent, so ``|Z_n|``
    is a property of the **potential** -- of the function of ``phi`` -- and
    not of how its series is written.  Every rewrite that leaves the
    potential unchanged up to a constant leaves ``|Z_n|`` unchanged:

    * splitting a line into several of the same ``|n|`` (audit M-F2's attack:
      ``PK(1+s)`` at ``PHASE`` plus ``PK s`` at ``PHASE + 180``);
    * a negative ``PK`` (``-A`` at ``PHASE`` is ``A`` at ``PHASE + 180``);
    * redistributing between ``PK`` and ``IDIVF`` (``IDIVF`` is applied per
      term, before summing);
    * the sign of ``PN``: AMBER reads a negative ``PN`` as "another term
      follows" and uses ``|PN|``, so the periodicity is taken as ``|n|``;
    * the spelling of the quartet: ``a-b-c-d`` and ``d-c-b-a`` are grouped
      as one type (:func:`_canonical_type_key`).

    Parameter sets are treated as **additive**, which is what
    :func:`amber_correction` and :meth:`ParameterSet.energy` do with them, and
    what the fit means by them.

    **An frcmod is not additive, and that is a file question, not this
    function's.**  Measured on 2026-12-09, tleap keys a file's ``DIHE``
    records by (type, ``|PN|``), keeps the *first* record of each and
    silently ignores later ones -- so the audit's split, *written to a file
    and built*, is not the same force field: tleap drops every second line
    and the prmtop carries ``(1+s)`` times every amplitude.  To measure a
    file, reduce it to what tleap builds first
    (``benchmarks.validation.cancellation_table.tleap_dihedral_series``);
    ``topology.read_frcmod`` does **not** do that (it sums a repeated
    periodicity inside a chain).  No fit writes a repeated (type, ``|n|``),
    so for every exported frcmod the three readings agree.

    ``n = 0`` terms are dropped: they are constants, carry no gradient, and
    are not legal AMBER records anyway.

    Returns ``{(type key, |n|): (Z_n, number of terms written)}``.  The count
    lets a caller keep a single-term group's amplitude **bit-identical** to
    ``|PK|/IDIVF``; see :func:`_canonical_amplitudes`.
    """
    out: Dict[Tuple[str, int], Tuple[complex, int]] = {}
    for ps in parameter_sets.values():
        key = _canonical_type_key(ps)
        for term in ps.terms:
            n = abs(int(term.periodicity))
            if n == 0:
                continue
            idivf = max(1, int(getattr(term, "idivf", 1) or 1))
            amp = float(term.pk) / idivf
            z = complex(
                amp * math.cos(math.radians(float(term.phase))),
                amp * math.sin(math.radians(float(term.phase))),
            )
            prev, count = out.get((key, n), (0j, 0))
            out[(key, n)] = (prev + z, count + 1)
    return out


def _canonical_amplitudes(
    parameter_sets: Mapping[str, ParameterSet],
) -> List[float]:
    """``|Z_n|`` for every (type, ``|n|``) the series touches, kcal/mol.

    A group written as a single term returns ``|PK|/IDIVF`` exactly, by the
    same arithmetic as before canonicalisation, so every fit this package
    produces -- which never writes two terms of one ``|n|`` for one type --
    keeps its diagnostics bit-for-bit.  Only a group of two or more terms goes
    through the phasor sum.
    """
    single: Dict[Tuple[str, int], float] = {}
    for ps in parameter_sets.values():
        key = _canonical_type_key(ps)
        for term in ps.terms:
            n = abs(int(term.periodicity))
            if n == 0:
                continue
            idivf = max(1, int(getattr(term, "idivf", 1) or 1))
            single[(key, n)] = abs(float(term.pk)) / idivf
    amps: List[float] = []
    for group, (z, count) in canonical_torsion_series(parameter_sets).items():
        amps.append(single[group] if count == 1 else abs(z))
    return amps


def _cancellation_diagnostics(
    parameter_sets: Mapping[str, ParameterSet],
    corr: np.ndarray,
    settings: FitSettings,
    *,
    quiet: bool = False,
) -> Dict[str, Any]:
    """How much of the exported series is cancellation rather than signal.

    A least-squares fit to *energies* never constrains the *gradient*.  When
    the design matrix is near-collinear the solver is free to reproduce the
    surface with large, nearly-cancelling amplitudes: the energies stay right
    at the fitted points and the forces do not.  The symptom is cheap to
    measure and is not visible in any RMSE, in the rank, or - crucially - in
    a rank-deficiency warning, because such a fit is usually **formally full
    rank**.

    The ratio is ``sum |Z_n|`` over the **canonical** series (one phasor per
    torsion type and ``|n|``, :func:`canonical_torsion_series`) divided by the
    peak-to-peak range of the correction those terms produce.  Near 1 means
    the amplitudes are commensurate with the energy they generate; 1,000
    means three orders of magnitude of cancellation *between torsion types
    or between instances*, which is the only kind a potential can carry.

    **Canonical, not as written (audit item 4, M-F2).**  Until 2026-12-09 the
    numerator was ``sum |PK|/IDIVF`` over the terms *as written*, so splitting
    each line into two that sum to it moved the ratio of an unchanged
    (additive) potential from 4.83 to 4,835.  (Written to an frcmod, that
    split is *not* an unchanged potential -- tleap keeps one line per
    (type, ``|n|``); see :func:`canonical_torsion_series`.)  Every fit this
    package produces writes one
    term per (type, ``|n|``), so for all of them the two definitions are
    bit-identical; the change matters only for a series assembled or edited
    elsewhere.  The as-written sum is still returned, as
    ``sum_abs_pk_as_written``, so the difference is visible.

    **What this number is for** (see DESIGN 3.8a): it separates
    *non-integrable* from *fine*, not *faithful* from *unfaithful*, and it
    does not measure force magnitude.  Measured over every export with an
    MD record (``benchmarks/validation/cancellation_invariance.py``): the
    three that blew up sit at 559 / 991 / 1068 and the thirteen that
    integrated at or below 18.4; no direct force diagnostic -- the largest
    single-torsion torque, that torque over the reference surface's own
    gradient, the largest Cartesian force on any sampled geometry or at the
    MD start -- separated them as widely, and the Cartesian forces did not
    separate them at all.

    Returns the raw numbers plus any warning messages, so a caller can assert
    on the numbers rather than on the text.
    """
    pks = _canonical_amplitudes(parameter_sets)
    as_written: List[float] = []
    for ps in parameter_sets.values():
        for term in ps.terms:
            idivf = max(1, int(getattr(term, "idivf", 1) or 1))
            as_written.append(abs(float(term.pk)) / idivf)

    sum_abs = float(np.sum(pks)) if pks else 0.0
    max_abs = float(np.max(pks)) if pks else 0.0

    finite = np.asarray(corr, dtype=float)
    finite = finite[np.isfinite(finite)]
    rng = float(finite.max() - finite.min()) if finite.size else float("nan")

    if not math.isfinite(rng) or rng <= 1e-12:
        ratio = float("inf") if sum_abs > 1e-12 else 0.0
    else:
        ratio = sum_abs / rng

    messages: List[str] = []
    if pks and math.isfinite(ratio) and ratio > settings.cancellation_severe:
        msg = (
            f"the exported torsion series relies on {ratio:.0f}x cancellation "
            f"(sum|PK|/IDIVF = {sum_abs:.2f} kcal/mol, max|PK| = {max_abs:.2f}, "
            f"for a correction whose range is only {rng:.2f}). "
            "ENERGIES ARE FITTED BUT GRADIENTS ARE NOT: assume this force "
            "field is NOT INTEGRABLE and do not run dynamics with it. A fit "
            "like this reproduced 1-butanol's surface to 0.2158 kcal/mol and "
            "destroyed the molecule within 20 fs at both 300 K and 1 K. The "
            "usual cause is design_mode='shared', whose instance-sum columns "
            "are near-collinear on a central bond"
        )
        messages.append(msg)
        if not quiet:
            logger.warning("%s", msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    elif pks and math.isfinite(ratio) and ratio > settings.cancellation_warn:
        msg = (
            f"the exported torsion series shows {ratio:.1f}x cancellation "
            f"(sum|PK|/IDIVF = {sum_abs:.2f} kcal/mol for a correction range "
            f"of {rng:.2f}), above cancellation_warn="
            f"{settings.cancellation_warn:g}. Amplitudes this large are fixed "
            "by cancellation, not by the data: they move with n_starts and "
            "with the geometry set, so do not trust the series off the "
            "sampled geometries. This is not a predicted MD failure (every "
            "recorded export between 10 and 100 integrated and was thermally "
            "faithful), but nothing between 18.4 and 559 has been run; "
            "ridge_auto brings a fit under this threshold"
        )
        messages.append(msg)
        if not quiet:
            logger.warning("%s", msg)

    return {
        "sum_abs_pk": sum_abs,
        "max_abs_pk": max_abs,
        "correction_range": rng,
        "cancellation_ratio": ratio,
        "messages": messages,
        # the pre-2026-12-09 numerator, kept so a rewrite is visible: equal to
        # sum_abs_pk for every fit this package produces, larger for a series
        # that writes one (type, |n|) as several lines
        "sum_abs_pk_as_written": float(np.sum(as_written)) if as_written else 0.0,
        "n_terms_as_written": len(as_written),
        "n_canonical_terms": len(pks),
    }


def fit_surface(
    angles_deg: np.ndarray,
    e_ref: Sequence[float],
    e_mm: Optional[Sequence[float]] = None,
    *,
    keys: Optional[Sequence[str]] = None,
    atom_types: Optional[Mapping[str, Tuple[str, str, str, str]]] = None,
    settings: Optional[FitSettings] = None,
) -> FitResult:
    """Convenience wrapper: fit straight from arrays (``nominal`` mode).

    ``angles_deg`` is ``(n_points, d)``.  Repeating a key in ``keys`` ties
    those dihedrals into a single parameter set.
    """
    data = fit_data_from_arrays(
        angles_deg, e_ref, e_mm, keys=keys, atom_types=atom_types
    )
    return fit(data, settings)


# ==========================================================================
# 6. export to AMBER
# ==========================================================================


def amber_terms_from_coefficients(
    cos_coeffs: Mapping[int, float],
    sin_coeffs: Mapping[int, float],
    *,
    pk_tol: float = 1e-10,
    idivf: int = 1,
) -> List[FitTerm]:
    """Fold a cos/sin pair into one AMBER term with **positive** ``PK``.

    ``a cos(n phi) + b sin(n phi) = A cos(n phi - delta)`` with
    ``A = hypot(a, b) >= 0`` and ``delta = atan2(b, a)``, so the exported
    term is ``PK * (1 + cos(PN * phi - PHASE))`` with ``PK = A >= 0`` -- v1
    wrote negative ``PK`` values instead, which is legal AMBER but hides the
    phase in a sign.

    ``PHASE`` is reported in ``[0, 360)``.  With ``phase_mode="symmetric"``
    only ``a`` is non-zero, so ``PHASE`` comes out as exactly 0 or 180.

    ``idivf`` is written through as ``pk = A * idivf`` so that AMBER's
    ``PK/IDIVF`` is the fitted amplitude.
    """
    if idivf < 1:
        raise ValueError(f"idivf must be >= 1, got {idivf}")
    periodicities = sorted(set(cos_coeffs) | set(sin_coeffs))
    terms: List[FitTerm] = []
    for n in periodicities:
        if n <= 0:
            raise ValueError(
                f"periodicity {n} cannot be exported: a constant is not a legal "
                "AMBER torsion term (see the module docstring)"
            )
        a = float(cos_coeffs.get(n, 0.0))
        b = float(sin_coeffs.get(n, 0.0))
        amp = math.hypot(a, b)
        if amp <= pk_tol:
            continue
        phase = math.degrees(math.atan2(b, a)) % 360.0
        terms.append(FitTerm(periodicity=int(n), pk=amp * idivf, phase=phase, idivf=idivf))
    return terms


def amber_correction(
    parameter_sets: Mapping[str, ParameterSet],
    angles: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Evaluate the exported AMBER torsion energy.

    ``sum_q sum_n (PK/IDIVF) * (1 + cos(PN * phi - PHASE))``, summed over all
    torsion instances of every parameter set, i.e. the instance-aware version
    of :meth:`parametrizani2.types.FitResult.correction` (which sums over
    parameter sets only).

    The result differs from the fitted correction ``c0 + sum a cos + b sin``
    by the constant ``sum(PK/IDIVF) - c0``; compare with
    :func:`rmse_relative`.
    """
    total: Optional[np.ndarray] = None
    for key, ps in parameter_sets.items():
        if key not in angles:
            continue
        block = np.asarray(angles[key], dtype=float)
        if block.ndim == 1:
            block = block[:, None]
        e = np.zeros(block.shape[0])
        for t in ps.terms:
            e += np.sum(
                (t.pk / t.idivf)
                * (1.0 + np.cos(np.radians(t.periodicity * block - t.phase))),
                axis=1,
            )
        total = e if total is None else total + e
    if total is None:
        raise KeyError("no angles supplied for any parameter set")
    return total


def fitted_energies(result: FitResult, angles: Mapping[str, np.ndarray],
                    e_mm: Optional[Sequence[float]] = None) -> np.ndarray:
    """``E_fit = E_MM + c0 + sum a cos(n phi) + b sin(n phi)``.

    This is the quantity whose residual against ``E_ref`` the fit minimises.
    Pass ``e_mm=None`` to get the correction alone (including ``c0``).
    """
    total: Optional[np.ndarray] = None
    for key, ps in result.parameter_sets.items():
        if key not in angles:
            continue
        block = np.asarray(angles[key], dtype=float)
        if block.ndim == 1:
            block = block[:, None]
        e = np.zeros(block.shape[0])
        for n, a in ps.cos_coeffs.items():
            e += a * np.sum(np.cos(np.radians(n * block)), axis=1)
        for n, b in ps.sin_coeffs.items():
            e += b * np.sum(np.sin(np.radians(n * block)), axis=1)
        total = e if total is None else total + e
    if total is None:
        raise KeyError("no angles supplied for any parameter set")
    total = total + result.constant
    if e_mm is not None:
        total = total + np.asarray(e_mm, dtype=float).ravel()
    return total


def nominal_multiplicity_warning(
    parameter_sets: Mapping[str, Any],
    inventory: Any,
    design_mode: str,
) -> Optional[str]:
    """Does a ``nominal`` export apply a parameter more than once?

    **Audit finding G-4.**  A frcmod ``DIHE`` record applies to *every*
    torsion instance of its atom-type quartet, but a ``nominal`` fit saw each
    driven torsion exactly **once**.  So for any fitted quartet with more than
    one instance in the molecule, the exported energy is multiplied by that
    instance count -- and the training RMSE cannot see it, because the fit was
    scored on the single driven angle.  The auditor measured the result as an
    export 2.3502 kcal/mol away from its own fit, with ``warnings: []``.

    ``shared`` mode is unaffected: its design matrix sums the instances, so
    the parameter it fits is already the per-instance one.

    Returns the message, or ``None`` when there is nothing to say.  Separate
    from :func:`fit` because the instance counts live in the
    :class:`~parametrizani2.topology.TorsionInventory`, which a bare
    ``FitData`` does not carry.
    """
    if str(design_mode) != "nominal":
        return None
    by_quartet = getattr(inventory, "by_quartet", None)
    if not by_quartet:
        return None
    multiplied = {
        key: len(by_quartet.get(key, ()))
        for key in parameter_sets
        if len(by_quartet.get(key, ())) > 1
    }
    if not multiplied:
        return None
    detail = ", ".join(
        f"{key} x{n}" for key, n in sorted(multiplied.items())
    )
    worst = max(multiplied.values())
    return (
        f"nominal design mode fitted {len(multiplied)} quartet(s) that the "
        f"molecule contains more than once ({detail}). A frcmod record "
        "applies to EVERY instance of its quartet, but a nominal fit saw each "
        f"driven torsion once, so the exported energy of these terms is up to "
        f"{worst}x too large -- and the training RMSE cannot show it, because "
        "the fit was scored on the single driven angle (DESIGN 3.4, audit "
        "G-4). Use design_mode='shared', which sums the instances and "
        "therefore fits the per-instance parameter."
    )


def rmse_relative(a: Sequence[float], b: Sequence[float]) -> float:
    """RMSE of two energy profiles after removing their means.

    The fitted energy carries the unexportable constant ``c0`` while the
    exported AMBER energy carries ``sum(PK)``, so the two differ by a
    constant *by construction*.  Every comparison between them -- round-trip
    tests, frcmod validation, RMSE against a reference surface computed with a
    different zero -- must therefore be done on relative energies.
    """
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    d = (x - x.mean()) - (y - y.mean())
    return float(np.sqrt(np.mean(d * d)))


def _type_string(ps: ParameterSet) -> str:
    """``c3-c3-c3-oh`` in AMBER's 2-character-per-type frcmod field.

    AMBER reads the atom types as ``(A2,1X)`` x 4, i.e. exactly 11
    characters, so types are padded and -- since an AMBER/GAFF atom type is
    at most two characters -- truncated to two.
    """
    if ps.atom_types is not None:
        types = [str(t) for t in ps.atom_types]
    else:
        types = ps.quartet_key.split("-")
    if len(types) != 4:
        types = (types + ["X"] * 4)[:4]
    return "-".join(f"{t[:2]:<2s}" for t in types)


def frcmod_dihe_lines(
    parameter_sets: Mapping[str, ParameterSet],
    *,
    idivf: Optional[int] = None,
) -> List[str]:
    """The ``DIHE`` lines of a frcmod, in AMBER's convention.

    ``IDIVF  PK  PHASE  PN``, with ``PN`` **negative on every term of a type
    except the last** (that is how AMBER knows the series continues), ``PK``
    positive, and ``PHASE`` in ``[0, 360)``.

    The atom-type field occupies the first 11 characters (``A2,1X`` x 4), as
    AMBER's fixed-format reader requires; the numbers after it are written
    with more digits than a hand-made frcmod so that a text round trip costs
    ~1e-7 kcal/mol rather than ~1e-5.
    """
    from .topology import phase_in_range  # local: keeps the import graph flat

    lines: List[str] = []
    for key in sorted(parameter_sets):
        ps = parameter_sets[key]
        terms = sorted(ps.terms, key=lambda t: t.periodicity)
        if not terms:
            continue
        type_str = _type_string(ps)
        for i, t in enumerate(terms):
            pn = t.periodicity if i == len(terms) - 1 else -t.periodicity
            div = idivf if idivf is not None else t.idivf
            phase = phase_in_range(t.phase, 6)
            lines.append(
                f"{type_str} {div:>4d} {t.pk:>13.7f} {phase:>13.6f} {float(pn):>6.1f}"
            )
    return lines


def constant_offset(
    result: FitResult,
    instance_counts: Optional[Mapping[str, int]] = None,
) -> float:
    """``E_fit - E_frcmod``, the unexportable constant, in kcal/mol.

    Every AMBER term is ``(PK/IDIVF) * (1 + cos(...))`` and that ``+1``
    contributes ``PK/IDIVF`` **once per torsion instance carrying the type**.
    In ``shared`` mode a methyl contributes three instances, so the offset is

        ``c0 - sum_q n_q sum_n PK_{q,n}/IDIVF_{q,n}``

    not ``c0 - sum_q sum_n PK/IDIVF``.  The multiplicities come from
    :attr:`~parametrizani2.types.FitResult.instances_per_set` (recorded by
    :func:`fit`) unless ``instance_counts`` overrides them; a set with no
    recorded count is taken as one instance, which is right in ``nominal``
    mode and is the old behaviour.

    Using the one-instance sum understates the offset whenever a set is
    carried by more than one instance -- measured on n-butane with the
    central torsion driven in ``shared`` mode, 6.1416 claimed against a true
    3.6797 kcal/mol.  Only the *stated* number was wrong: the offset is
    constant, and every comparison in the package is mean-centred
    (:func:`rmse_relative`), so no fitted or exported parameter depended on
    it.
    """
    counts = instance_counts if instance_counts is not None else (
        result.instances_per_set or {}
    )
    total = 0.0
    for key, ps in result.parameter_sets.items():
        n = int(counts.get(key, 1) or 1)
        total += n * sum(t.pk / t.idivf for t in ps.terms)
    return float(result.constant - total)


def to_frcmod(
    result: FitResult,
    *,
    title: Optional[str] = None,
    idivf: Optional[int] = None,
    instance_counts: Optional[Mapping[str, int]] = None,
) -> str:
    """A minimal, loadable frcmod carrying the fitted torsion terms.

    **The fitted constant is not written and cannot be written.**  A frcmod
    has no constant term, so the exported force field reproduces the fitted
    energy only up to a constant.  That constant is :func:`constant_offset`
    -- which counts ``+PK/IDIVF`` once per torsion *instance*, not once per
    parameter set -- and it is stated in the title line, logged at warning
    level, and must be removed before any RMSE comparison
    (:func:`rmse_relative`).
    """
    offset = constant_offset(result, instance_counts)
    counts = instance_counts if instance_counts is not None else (
        result.instances_per_set or {}
    )
    multi = {k: int(v) for k, v in counts.items() if int(v) > 1}
    note = (
        f"fitted constant c0 = {result.constant:.6f} kcal/mol is NOT exportable; "
        f"E_fit - E_frcmod = {offset:.6f} kcal/mol (compare relative energies only)"
    )
    if multi:
        note += f"; instances per set {multi}"
    logger.warning("to_frcmod: %s", note)
    head = title or "ParametrizANI2 fitted torsion parameters"
    lines = [f"{head} | {note}", "MASS", "", "BOND", "", "ANGLE", "", "DIHE"]
    lines += frcmod_dihe_lines(result.parameter_sets, idivf=idivf)
    lines += ["", "IMPROPER", "", "NONBON", ""]
    return "\n".join(lines) + "\n"


# ==========================================================================
# 7. basis == "v1": the d = 1 regression path
# ==========================================================================


@dataclass
class V1FitResult:
    """Faithful reproduction of ParametrizANI v1's 1-D dihedral fit.

    Reproduces, deliberately and only here:

    * v1's term list ``mult = [0,1,1,2,2,3,6]``,
      ``offsets = [0,0,120,0,120,0,0]``;
    * v1's six nested run sequences;
    * v1's phase convention ``cos(n*phi - offset)`` (the AMBER one);
    * v1's min-shifting of both profiles (``ref - min(ref)``, and
      ``mm - min(mm)`` only when ``|min(mm)| > 1e-8``);
    * v1's ``np.linalg.lstsq(..., rcond=None)`` with **no** column scaling;
    * v1's "largest term set wins" selection (``best = max_terms - 1``),
      regardless of RMSE.
    """

    angles: np.ndarray
    ref_norm: np.ndarray
    mm_norm: np.ndarray
    run_sequences: Tuple[Tuple[int, ...], ...]
    coefficients: List[np.ndarray]
    all_rmse: List[float]
    fitted: List[np.ndarray]
    best_index: int
    multiplicities: Tuple[int, ...] = V1_MULTIPLICITIES
    phase_offsets: Tuple[float, ...] = V1_PHASE_OFFSETS

    @property
    def best_coeffs(self) -> np.ndarray:
        return self.coefficients[self.best_index]

    @property
    def best_rmse(self) -> float:
        return self.all_rmse[self.best_index]

    @property
    def best_fit(self) -> np.ndarray:
        return self.fitted[self.best_index]

    @property
    def best_sequence(self) -> Tuple[int, ...]:
        return self.run_sequences[self.best_index]

    def terms(self) -> List[Tuple[int, float, float]]:
        """``(multiplicity, offset, coefficient)`` of the selected run."""
        return [
            (self.multiplicities[j], self.phase_offsets[j], float(c))
            for j, c in zip(self.best_sequence, self.best_coeffs)
        ]

    def as_fit_result(
        self,
        quartet_key: str = "v1",
        atom_types: Optional[Tuple[str, str, str, str]] = None,
        settings: Optional[FitSettings] = None,
    ) -> FitResult:
        """Re-express the v1 fit in the ParametrizANI2 contract.

        The identity used is exact:
        ``c*(1 + cos(n phi - off)) = c + c*cos(off)*cos(n phi)
        + c*sin(off)*sin(n phi)``, so the v1 coefficients map onto a global
        constant plus cos/sin pairs without changing the fitted function.
        The ``mult = 0`` term contributes ``2*c`` to the constant.
        """
        cos_c: Dict[int, float] = {}
        sin_c: Dict[int, float] = {}
        constant = 0.0
        for n, off, c in self.terms():
            if n == 0:
                constant += c * (1.0 + math.cos(math.radians(-off)))
                continue
            constant += c
            cos_c[n] = cos_c.get(n, 0.0) + c * math.cos(math.radians(off))
            sin_c[n] = sin_c.get(n, 0.0) + c * math.sin(math.radians(off))
        settings = settings or FitSettings(basis="v1")
        terms = amber_terms_from_coefficients(
            cos_c, sin_c, pk_tol=settings.export_pk_tol, idivf=settings.idivf
        )
        ps = ParameterSet(
            quartet_key=quartet_key,
            atom_types=atom_types,
            terms=terms,
            cos_coeffs=cos_c,
            sin_coeffs=sin_c,
        )
        resid = self.ref_norm - self.best_fit
        return FitResult(
            parameter_sets={quartet_key: ps},
            constant=constant,
            rmse_train=float(self.best_rmse),
            rmse_cv=None,
            n_points=int(self.angles.size),
            n_params=int(self.best_coeffs.size),
            rank=int(self.best_coeffs.size),
            condition_number=float("nan"),
            rank_deficient=False,
            warnings=[
                "basis='v1' compatibility mode: v1's min-shifting, its "
                "(1+cos) basis and its 'largest term set wins' selection are "
                "reproduced on purpose; this is NOT the default path",
            ],
            term_sets={quartet_key: sorted(cos_c)},
            residuals=resid,
            settings=settings,
            coefficients=self.best_coeffs,
            column_labels=[
                f"v1 n={n} off={off:g}" for n, off, _ in self.terms()
            ],
            fitted=self.best_fit,
            n_dropped={},
        )

    def frcmod_block_v1(
        self,
        atom_types: Optional[Sequence[str]] = None,
        idivf: int = 1,
    ) -> str:
        """Byte-compatible copy of v1's ``_format_frcmod_params`` output.

        Kept **only** to document v1's two export quirks, both reproduced
        here on purpose and neither reproduced by :func:`to_frcmod`:

        1. terms with ``periodicity <= 0`` are skipped, so v1's ``mult = 0``
           coefficient (13.399 on ``qm.dat``, i.e. a 26.8 kcal/mol constant)
           never reaches the force field;
        2. ``PK`` is written with the fitted sign, so v1 emits **negative**
           ``PK`` values.
        """
        types = list(atom_types) if atom_types else ["X", "X", "X", "X"]
        type_str = "-".join(str(t) for t in types[:4])
        lines = ["DIHE"]
        valid = [(n, off, c) for n, off, c in self.terms() if n > 0]
        for idx, (n, off, c) in enumerate(valid):
            pn = -abs(n) if idx < len(valid) - 1 else abs(n)
            lines.append(f"{type_str}   {idivf}   {c:10.4f}  {off:8.2f}  {pn:6.1f}")
        return "\n".join(lines)


def fit_v1_profile(
    angles_deg: Sequence[float],
    e_ref: Sequence[float],
    e_mm: Optional[Sequence[float]] = None,
    *,
    weights: Optional[Sequence[float]] = None,
    max_terms: int = 6,
    run_sequences: Tuple[Tuple[int, ...], ...] = V1_RUN_SEQUENCES,
    multiplicities: Sequence[int] = V1_MULTIPLICITIES,
    phase_offsets: Sequence[float] = V1_PHASE_OFFSETS,
    phase_shifts: Sequence[int] = V1_PHASE_SHIFTS,
) -> V1FitResult:
    """ParametrizANI v1's 1-D fit, reproduced exactly (the regression path).

    Everything v1 does is kept, including the parts ParametrizANI2 does not
    do by default: the min-shifting of both profiles, the ``(1 + cos)`` basis
    whose constants are collinear, ``rcond=None``, rows multiplied by ``w``
    (not ``sqrt(w)``), and "largest term set wins".

    Parameters
    ----------
    max_terms
        How many of the six nested run sequences to evaluate.  As in v1 it
        also *selects* the answer: the ``max_terms``-th run is the result.
    """
    phi = np.asarray(angles_deg, dtype=float).ravel()
    ref = np.asarray(e_ref, dtype=float).ravel()
    mm = np.zeros_like(ref) if e_mm is None else np.asarray(e_mm, dtype=float).ravel()
    if phi.shape != ref.shape or phi.shape != mm.shape:
        raise ValueError(
            f"shape mismatch: angles {phi.shape}, e_ref {ref.shape}, e_mm {mm.shape}"
        )
    if not (np.all(np.isfinite(phi)) and np.all(np.isfinite(ref)) and np.all(np.isfinite(mm))):
        raise ValueError("non-finite input")
    n = phi.size
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).ravel()

    max_terms = min(int(max_terms), len(run_sequences))
    if max_terms < 1:
        raise ValueError("max_terms must be >= 1")

    # v1's energy reference: shift ref by its own minimum, and mm by its own
    # minimum only when that minimum is not already ~0.
    ref_norm = ref - np.min(ref)
    mm_min = float(np.min(mm))
    mm_norm = mm - mm_min if abs(mm_min) > V1_SMALL_REAL else mm.copy()

    coeffs_all: List[np.ndarray] = []
    rmse_all: List[float] = []
    fitted_all: List[np.ndarray] = []

    for sequence in run_sequences[:max_terms]:
        cols = []
        for j in sequence:
            nm = int(multiplicities[j])
            off = math.radians(float(phase_offsets[j]))
            sgn = 1.0 if phase_shifts[j] == 1 else -1.0
            cols.append(1.0 + sgn * np.cos(nm * np.radians(phi) - off))
        A = np.column_stack(cols)
        # v1 multiplies rows by w (not sqrt(w)): reproduced here on purpose.
        Aw = A * w[:, None]
        bw = (ref_norm - mm_norm) * w
        coeffs, _res, _rank, _sv = np.linalg.lstsq(Aw, bw, rcond=None)
        fitted = mm_norm + A @ coeffs
        coeffs_all.append(coeffs)
        fitted_all.append(fitted)
        rmse_all.append(float(np.sqrt(np.mean((fitted - ref_norm) ** 2))))

    return V1FitResult(
        angles=phi,
        ref_norm=ref_norm,
        mm_norm=mm_norm,
        run_sequences=tuple(run_sequences[:max_terms]),
        coefficients=coeffs_all,
        all_rmse=rmse_all,
        fitted=fitted_all,
        best_index=max_terms - 1,
        multiplicities=tuple(multiplicities),
        phase_offsets=tuple(float(o) for o in phase_offsets),
    )


def _fit_v1_from_data(data: FitData, settings: FitSettings) -> FitResult:
    """``FitSettings(basis="v1")`` dispatch: d = 1, one torsion, no sharing."""
    if len(data.angles) != 1:
        raise ValueError(
            "basis='v1' is a d=1 compatibility mode; it cannot fit "
            f"{len(data.angles)} parameter sets simultaneously"
        )
    key = data.keys[0]
    block = data.angles[key]
    if block.shape[1] != 1:
        raise ValueError(
            "basis='v1' cannot use shared torsion instances "
            f"({block.shape[1]} instances in group {key!r})"
        )
    v1 = fit_v1_profile(
        block[:, 0],
        data.e_ref,
        data.e_mm,
        weights=data.weights,
        max_terms=settings.v1_max_terms,
    )
    return v1.as_fit_result(
        quartet_key=key, atom_types=data.atom_types.get(key), settings=settings
    )


# ==========================================================================
# 8. the legacy rotprof.py fit, solved properly (for the comparison tests)
# ==========================================================================


def legacy_rotprof_fit(
    phis_deg: np.ndarray,
    e_ref: Sequence[float],
    e_mm: Sequence[float],
    sequence: Sequence[int],
    *,
    weights: Optional[Sequence[float]] = None,
    mult0_rule: str = "first",
    convention: str = "rotprof",
    multiplicities: Sequence[int] = V1_MULTIPLICITIES,
    offsets: Sequence[float] = V1_PHASE_OFFSETS,
    phase_shifts: Sequence[int] = V1_PHASE_SHIFTS,
    rcond: float = 1e-10,
    quiet: bool = True,
) -> Tuple[SolveResult, np.ndarray, List[str]]:
    """``rotprof.py``'s basis and weighting, solved with scaled ``lstsq``.

    Used to show that the replacement numerics reproduce the old
    normal-equations + Gauss-Jordan coefficients on well-conditioned data,
    and to diagnose the configurations where the old code silently fell back
    to a pseudo-inverse.  Column order matches ``rotprof.py``'s ``coeff_map``
    (dihedral-major, term index ascending).

    ``rotprof.py`` builds ``A^T W A`` and ``A^T W y`` with ``W`` applied once,
    i.e. it minimises ``sum w r^2`` -- the same objective as the ``sqrt(w)``
    row scaling used here (and *not* what v1 does).

    Returns
    -------
    (solve_result, design_matrix, column_labels)
    """
    A, labels = legacy_design_matrix(
        phis_deg,
        sequence,
        multiplicities=multiplicities,
        offsets=offsets,
        phase_shifts=phase_shifts,
        convention=convention,
        mult0_rule=mult0_rule,
    )
    y = np.asarray(e_ref, dtype=float).ravel() - np.asarray(e_mm, dtype=float).ravel()
    sol = solve_lls(
        A, y, weights, rcond=rcond, labels=labels, quiet=quiet,
        context="legacy rotprof fit",
    )
    return sol, A, labels
