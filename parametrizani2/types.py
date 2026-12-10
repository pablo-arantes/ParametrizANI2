"""
Shared data contracts for ParametrizANI2.

This module is the *interface* between the independently developed
sub-packages (conformers, reference, mm, sampling, driver, fitting,
topology).  It deliberately has no heavy dependencies beyond numpy so that
it can be imported anywhere.

All angles are in **degrees**, wrapped to the canonical half-open interval
[-180, 180).  All energies are in **kcal/mol**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "wrap_deg",
    "periodic_distance",
    "DihedralSpec",
    "TorsionInstance",
    "SamplePoint",
    "FitTerm",
    "ParameterSet",
    "FitResult",
    "FitSettings",
]

# --------------------------------------------------------------------------
# angle helpers (canonical everywhere in the package)
# --------------------------------------------------------------------------


def wrap_deg(x):
    """Wrap angle(s) in degrees to the half-open interval [-180, 180).

    ``+180`` maps to ``-180`` so that the two names of the same grid node
    collapse onto one canonical value.  This is what makes periodic
    de-duplication (and grid sampling without replacement) well defined.
    """
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def periodic_distance(a, b):
    """Euclidean distance in degrees on the periodic torus T^d."""
    d = wrap_deg(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))
    return float(np.sqrt(np.sum(d * d)))


# --------------------------------------------------------------------------
# what we are fitting
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DihedralSpec:
    """One torsion that is being *driven* and *fitted*.

    Parameters
    ----------
    indices
        0-based atom indices ``(i, j, k, l)`` of the driven torsion.
    atom_types
        GAFF/GAFF2 atom-type quartet, e.g. ``("c3", "c3", "c3", "oh")``.
        This is what identifies the *parameter set*: two DihedralSpecs with
        the same canonical quartet share one set of fitted parameters
        (tied parameters).
    in_ring
        True if the four atoms lie in a ring; ring torsions cannot be
        driven freely and need the closure-aware code path.
    name
        Human-readable label used in filenames and plots.
    """

    indices: Tuple[int, int, int, int]
    atom_types: Optional[Tuple[str, str, str, str]] = None
    in_ring: bool = False
    name: str = ""

    @property
    def central_bond(self) -> Tuple[int, int]:
        return (self.indices[1], self.indices[2])

    @property
    def quartet_key(self) -> str:
        """Canonical, direction-independent key for the atom-type quartet.

        AMBER torsion types are symmetric under reversal, so ``a-b-c-d`` and
        ``d-c-b-a`` are the same parameter set.  The lexicographically
        smaller spelling is used as the key.
        """
        if self.atom_types is None:
            return "-".join(str(i) for i in self.indices)
        fwd = "-".join(self.atom_types)
        rev = "-".join(reversed(self.atom_types))
        return min(fwd, rev)


@dataclass(frozen=True)
class TorsionInstance:
    """A torsion in the molecule that *receives* a fitted parameter set.

    In ``shared`` design-matrix mode the basis column for a parameter set is
    the sum over every instance carrying that set, not just the driven one.
    """

    indices: Tuple[int, int, int, int]
    quartet_key: str
    idivf: int = 1
    is_driven: bool = False


# --------------------------------------------------------------------------
# one computed point of the surface
# --------------------------------------------------------------------------


@dataclass
class SamplePoint:
    """One computed point on the d-dimensional surface.

    A point is only usable in a fit when ``ok`` is True.  Failures are kept
    in the table (never dropped silently) with ``ok=False`` and a reason, so
    that a run can be audited and resumed.
    """

    point_id: int
    target: Tuple[float, ...]            # requested dihedral values (deg)

    # reference (ML / QM) side
    e_ref: Optional[float] = None        # kcal/mol, absolute
    angles_ref: Optional[Tuple[float, ...]] = None   # achieved, from relaxed geom
    geom_ref: Optional[np.ndarray] = None            # (natoms, 3) Angstrom

    # MM side (torsions of interest zeroed)
    e_mm: Optional[float] = None         # kcal/mol, restraint penalty REMOVED
    e_mm_restraint: Optional[float] = None           # diagnostic
    angles_mm: Optional[Tuple[float, ...]] = None
    geom_mm: Optional[np.ndarray] = None

    # all torsion instances measured on the geometry used for the fit,
    # keyed by instance index into the TorsionInstance list
    angles_instances: Optional[Dict[int, float]] = None

    ok: bool = False
    reason: str = ""
    strategy: str = ""                   # which conformer generator produced it
    wall_time: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def delta(self) -> Optional[float]:
        """E_ref - E_MM, the quantity the torsion series must reproduce."""
        if self.e_ref is None or self.e_mm is None:
            return None
        return self.e_ref - self.e_mm


# --------------------------------------------------------------------------
# fit results
# --------------------------------------------------------------------------


@dataclass
class FitTerm:
    """One fitted Fourier term, already in AMBER frcmod conventions.

    ``E = pk * (1 + cos(periodicity * phi - phase))`` with ``pk >= 0``.
    """

    periodicity: int
    pk: float              # kcal/mol, >= 0
    phase: float           # degrees, [0, 360)
    idivf: int = 1


@dataclass
class ParameterSet:
    """All fitted terms for one atom-type quartet."""

    quartet_key: str
    atom_types: Optional[Tuple[str, str, str, str]]
    terms: List[FitTerm] = field(default_factory=list)
    # raw linear coefficients, for round-trip / debugging
    cos_coeffs: Dict[int, float] = field(default_factory=dict)
    sin_coeffs: Dict[int, float] = field(default_factory=dict)

    def energy(self, phi_deg):
        """Evaluate the AMBER torsion energy of this set at angle(s)."""
        phi = np.asarray(phi_deg, dtype=float)
        out = np.zeros_like(phi)
        for t in self.terms:
            out += (t.pk / t.idivf) * (
                1.0 + np.cos(np.radians(t.periodicity * phi - t.phase))
            )
        return out


@dataclass
class FitResult:
    """Outcome of one n-dimensional fit."""

    parameter_sets: Dict[str, ParameterSet]
    constant: float                    # global energy offset, fitted, not exported
    rmse_train: float
    #: cross-validated RMSE of the selected model, scored at the penalty the
    #: final fit actually used -- so it is comparable with
    #: :attr:`rmse_train` (audit finding G 3.8)
    rmse_cv: Optional[float] = None
    #: the same score with **no** penalty, which is what the term search
    #: selected on.  Equal to :attr:`rmse_cv` when no ridge was applied; when
    #: one was, the pair shows what the penalty cost on held-out points
    rmse_cv_unridged: Optional[float] = None
    n_points: int = 0
    n_params: int = 0
    rank: int = 0
    condition_number: float = float("nan")
    rank_deficient: bool = False
    warnings: List[str] = field(default_factory=list)
    term_sets: Dict[str, List[int]] = field(default_factory=dict)
    residuals: Optional[np.ndarray] = None
    settings: Optional["FitSettings"] = None

    # ---- diagnostics filled in by fitting.py ----------------------------
    #: raw linear coefficients, in column order of ``column_labels``
    coefficients: Optional[np.ndarray] = None
    column_labels: List[str] = field(default_factory=list)
    #: labels of the columns a pivoted QR found to be linearly dependent
    dependent_columns: List[str] = field(default_factory=list)
    #: E_fit = E_MM + c0 + correction, at the points actually fitted
    fitted: Optional[np.ndarray] = None
    #: weighted training RMSE, i.e. sqrt(sum(w r^2) / sum(w))
    rmse_train_weighted: Optional[float] = None
    #: points excluded before fitting, by reason (failed, capped, duplicate)
    n_dropped: Dict[str, int] = field(default_factory=dict)
    #: ``{quartet_key: how many torsion instances carried that set in the
    #: design matrix}``.  1 for every set in ``nominal`` mode; in ``shared``
    #: mode a methyl contributes three.  Needed to state the unexportable
    #: constant correctly: every AMBER term contributes ``+PK/IDIVF`` **per
    #: instance**, so the offset between ``E_fit`` and the exported energy is
    #: ``c0 - sum_q n_q sum_n PK/IDIVF``, not ``c0 - sum_q sum_n PK/IDIVF``.
    instances_per_set: Dict[str, int] = field(default_factory=dict)
    #: (term_sets, cv_score) for every candidate model selection visited
    selection_trace: List[Tuple[Dict[str, Tuple[int, ...]], float]] = field(
        default_factory=list
    )

    # ---- exported-amplitude health (see FitSettings.cancellation_warn) ----
    #: ``sum |Z_n|`` over the **canonical** exported series, kcal/mol: one
    #: phasor ``Z_n = sum PK/IDIVF * exp(i PHASE)`` per torsion type and
    #: ``|n|`` (``fitting.canonical_torsion_series``), so that rewriting the
    #: same potential as more lines cannot move it. Every fit this package
    #: produces writes one term per type and ``|n|``, for which this equals
    #: ``sum |PK|/IDIVF`` over the terms as written.
    sum_abs_pk: float = float("nan")
    #: the largest single canonical ``|Z_n|``, kcal/mol.
    max_abs_pk: float = float("nan")
    #: peak-to-peak range of the fitted torsion correction, kcal/mol. The
    #: fitted constant does not affect it, a range being shift-invariant.
    correction_range: float = float("nan")
    #: The ridge penalty actually applied, after any automatic escalation
    #: (see ``FitSettings.ridge_auto``). 0.0 means none was needed -- or, when
    #: :attr:`ridge_failed` is True, that none on the ladder was enough.
    ridge_used: float = 0.0
    #: True when ``ridge_auto`` walked the whole ``ridge_ladder`` without
    #: bringing ``cancellation_ratio`` under ``cancellation_warn``.  The fit
    #: then ships at the starting penalty (unregularised by default), a
    #: ``RuntimeWarning`` is raised and the reason is in :attr:`warnings`.
    #: Measured by the auditor on guaiacol at 3 of 6 point budgets, shipping
    #: ``max|PK|`` = 3.2e7 kcal/mol.
    ridge_failed: bool = False
    #: ``sum_abs_pk / correction_range``: how much larger the exported
    #: amplitudes are than the surface they produce. Near 1 for a ``nominal``
    #: fit. The numerator is a property of the potential; the denominator is a
    #: range over the *sampled* geometries, so the ratio describes the force
    #: field on that sample. What it predicts, measured over every export with
    #: an MD record (``benchmarks/validation/cancellation_invariance.py``):
    #: above ``FitSettings.cancellation_severe`` every one blew up (3/3) and
    #: below it none did (0/13). It does **not** rank thermal fidelity and does
    #: not measure force magnitude.
    cancellation_ratio: float = float("nan")

    def correction(self, angles_by_quartet: Dict[str, np.ndarray]) -> np.ndarray:
        """Total torsion correction (no constant) for given angles.

        .. warning::

           **This is the ``nominal``-mode evaluator only.** It passes one
           angle array per parameter set and therefore accounts for exactly
           one torsion instance per set. In ``shared`` mode a parameter set
           is carried by *every* matching torsion instance in the molecule
           (a methyl contributes three), and the correct energy is the sum
           over all of them - which this method does not compute.

           Using this on a ``shared``-mode fit silently under-counts the
           correction. For the instance-aware evaluators use
           :func:`parametrizani2.fitting.amber_correction` and
           :func:`parametrizani2.fitting.fitted_energies`.
        """
        total = None
        for key, phis in angles_by_quartet.items():
            ps = self.parameter_sets.get(key)
            if ps is None:
                continue
            e = ps.energy(phis)
            total = e if total is None else total + e
        return total if total is not None else np.zeros(1)


@dataclass
class FitSettings:
    """Every scientific knob of the fitting engine, explicit and recorded."""

    basis: str = "gaff"                  # gaff | hopkins | v1
    periodicities: Tuple[int, ...] = (1, 2, 3, 4, 6)
    phase_mode: str = "asymmetric"       # asymmetric | symmetric
    design_mode: str = "shared"          # shared | nominal
    angle_source: str = "mm"             # mm | ref | target
    weight_mode: str = "uniform"         # uniform | boltzmann
    kT: float = 0.593                    # kcal/mol, 298.15 K
    energy_cap: Optional[float] = None   # drop points above cap (kcal/mol)
    global_constant: bool = True
    model_selection: str = "kfold"       # kfold | holdout | fixed
    n_folds: int = 5
    #: salts the hash that assigns each point to a CV fold
    #: (``fitting._fold_order``).  The folds are a function of the points and
    #: this seed only -- never of the order the points are stored in.
    random_state: int = 0
    dedup_tol_deg: float = 1e-6

    # ---- numerics ------------------------------------------------------
    #: explicit rcond for np.linalg.lstsq on the *column-scaled* matrix.
    #: Never None: the NumPy default depends on the matrix shape and the
    #: machine epsilon, which makes rank decisions irreproducible.
    rcond: float = 1e-10
    #: Condition number (of the column-scaled matrix) above which a warning is
    #: emitted even though the matrix is formally full rank.
    #:
    #: **Was 1.0e8 until 2026-11-25, which was three orders of magnitude too
    #: loose to catch the failure it exists for.** A ``shared`` fit is
    #: near-collinear for a geometric reason - on a central bond every torsion
    #: is the same dihedral shifted by roughly a multiple of 120 deg, and two
    #: hydrogens at ``phi +- 120`` sum to ``-cos(phi)``, anti-proportional to a
    #: one-instance ``+cos(phi)`` column. Measured condition numbers:
    #: ``nominal`` 1.015 / 1.034 / 1.059 and ``shared`` 1.76e2 / 5.29e4 /
    #: 9.17e5 for butane / 1-butanol / CH3CH2SSCH2OH. The 1-butanol ``shared``
    #: fit, which the project treats as its reference, sat at 5.29e4 - formally
    #: full rank, so nothing warned - and its exported force field destroys the
    #: molecule within 20 fs of dynamics.
    #:
    #: 1.0e3 is the level at which a 0.1% perturbation of the data moves the
    #: coefficients by 100%, i.e. where the exported amplitudes stop being
    #: physically meaningful. See also :attr:`cancellation_warn`, which is the
    #: better-targeted diagnostic.
    cond_warn: float = 1.0e3

    #: Tikhonov (ridge) penalty on the cosine/sine coefficients, never on the
    #: global constant. ``0.0`` disables it.
    #:
    #: Exists for one specific, measured pathology: in ``shared`` mode the
    #: quartets' columns on a single central bond are near-parallel (every
    #: torsion about a bond is the same dihedral shifted by the substituent
    #: angle), so least squares reproduces the surface with large cancelling
    #: amplitudes that fit the energies and destroy the gradients. The
    #: degenerate directions carry no signal, so a small penalty selects the
    #: **minimum-norm** member of a family the data cannot distinguish -- the
    #: only member that transfers.
    #:
    #: Applied to the column-scaled matrix, so one value is comparable across
    #: columns.
    #:
    #: Used as the **starting** value when :attr:`ridge_auto` is on.
    ridge: float = 0.0

    #: Escalate :attr:`ridge` automatically until the exported series is
    #: integrable, i.e. until ``cancellation_ratio <= cancellation_warn``.
    #:
    #: **A fixed penalty cannot be right**, because the value needed spans
    #: three decades across three molecules: the smallest lambda that yields a
    #: healthy fit is 1e-6 for butane, 1e-4 for 1-butanol and 1e-3 for
    #: CH3CH2SSCH2OH. So the rule is "the least regularization that produces a
    #: usable force field" rather than a magic constant, which also means the
    #: accuracy cost is never paid beyond what integrability requires.
    #:
    #: Measured outcome against the integrable alternative (``nominal``):
    #: butane 0.0178 vs 0.0171, 1-butanol **0.2677 vs 0.2997**, ccssco
    #: **1.6886 vs 1.7546** -- so this dominates ``nominal`` on two of three
    #: molecules and ties on the third, while keeping the ``shared``
    #: semantics that make the parameters correct for *every* instance.
    #:
    #: Only ever applies in ``design_mode="shared"``; ``nominal`` fits are
    #: already well conditioned (condition number ~1.03) and are left alone.
    ridge_auto: bool = True

    #: Decade ladder the automatic search walks. Deliberately coarse: the
    #: objective is a usable force field, not an optimal penalty.
    ridge_ladder: Tuple[float, ...] = (
        1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0,
    )

    #: Warn when :attr:`FitResult.cancellation_ratio` exceeds this; also the
    #: level :attr:`ridge_auto` escalates the ridge to get under.
    #:
    #: Above it the exported amplitudes are fixed by cancellation rather than
    #: by the data: they move with ``n_starts`` (acetanilide at 24 deg, ridged:
    #: 9.42 at 4 starts, 4.06 at 8) and with the geometry set, and the series
    #: is not to be trusted off the sampled geometries. That is all it means.
    #: It is **not** a predicted MD failure: every recorded export between 10
    #: and 100 -- four unregularised ``shared`` fits at 11.7-18.4 -- integrated
    #: and was thermally faithful at 5 ps equilibration. Nor is a ratio below
    #: it a promise of fidelity; it was never tested against one, because at
    #: 5 ps no recorded export is unfaithful.
    #:
    #: Measured (re-measured 2026-12-09 under the canonical definition):
    #: ``nominal`` 0.54 / 0.65 / 0.75 (butane / 1-butanol / CH3CH2SSCH2OH);
    #: ridged ``shared`` 2.65-9.63. Kept at 10.0 -- the data give no reason to
    #: move it either way.
    cancellation_warn: float = 10.0

    #: Above this ratio the exported force field should be assumed **not
    #: integrable**: the warning says so explicitly rather than describing a
    #: conditioning concern. Every export with an MD record, re-measured
    #: 2026-12-09: the three that blew up sit at 559 (1-butanol ``shared``),
    #: 991 (butane ``shared`` before the A-P1 fix) and 1068 (glycol
    #: ``shared``); the thirteen that integrated at or below 18.4. 100 is
    #: within 2% of the gap's geometric mean (101): 5.4x above the highest
    #: integrable export, 5.6x below the mildest blow-up. Three positives make
    #: this a separation, not a calibrated rate.
    cancellation_severe: float = 100.0
    #: "warn" (default) or "raise" when the design matrix is rank deficient
    on_rank_deficient: str = "warn"

    # ---- model selection ------------------------------------------------
    #: "greedy" (default, forward stepwise over (quartet, periodicity)),
    #: "ladder" (climb the pre-ordered nested ladders), "exhaustive"
    #: (product of the per-quartet ladders) or "none" (use the full basis)
    term_search: str = "greedy"
    #: minimum CV-RMSE improvement (kcal/mol) that justifies one more
    #: parameter; stops the search from buying noise with parameters
    cv_tol: float = 1.0e-4
    #: order in which periodicities enter the nested ladder; None means
    #: basis.default_term_priority (3, then 1, then 2, then the rest)
    term_priority: Optional[Tuple[int, ...]] = None
    #: fraction held out when model_selection == "holdout"
    holdout_frac: float = 0.2

    # ---- periodic de-duplication ---------------------------------------
    #: "first" (default, keep the first of a duplicate group), "mean"
    #: (average their energies) or "off"
    dedup_mode: str = "first"

    # ---- shared-mode instance keying (DESIGN 5.2) -----------------------
    #: ``SamplePoint.angles_instances`` is keyed by **position** in a
    #: ``TorsionInstance`` list that the point does not carry, so a refit
    #: handed a different list of the same length silently assigns measured
    #: angles to the wrong parameter sets.  Phase 3 measured the damage: on
    #: 1-butanol a permuted 18-instance list raises the true (full-grid)
    #: RMSE from 0.38 to 17.34 kcal/mol while the *training* RMSE barely
    #: moves, and on CH3CH2SSCH2OH from 1.97 to 66.99 with a training RMSE
    #: that is actually **lower** than the correct fit's.  No training
    #: diagnostic can catch it.
    #:
    #: So ``build_fit_data`` cross-checks the list against the data: each
    #: driven dihedral must be present in the instance list, and the angle
    #: stored at its position must equal the driven angle measured on the
    #: same geometry.  ``"raise"`` (default), ``"warn"`` or ``"off"``.
    verify_instance_keying: str = "raise"
    #: tolerance (degrees) of that cross-check.  The two numbers are
    #: measured on the same geometry by the same code, so they agree
    #: exactly in practice; 1 deg is pure slack.
    instance_keying_tol_deg: float = 1.0

    # ---- export ---------------------------------------------------------
    #: terms with pk below this (kcal/mol) are not written to the frcmod
    export_pk_tol: float = 1.0e-10
    #: IDIVF written to the frcmod.  1 is the natural value because the
    #: ``shared`` design mode sums over torsion instances explicitly.
    idivf: int = 1

    # ---- basis == "v1" compatibility mode -------------------------------
    #: number of v1 run sequences to evaluate (v1's ``max_terms``)
    v1_max_terms: int = 6
