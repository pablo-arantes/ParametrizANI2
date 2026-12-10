"""
Sparse sampling of the d-dimensional dihedral torus.

The scientific premise (C. Hopkins, PhD thesis, University of Florida, Ch. 3,
Roitberg group) is that a *random* set of points taken off a d-dimensional
grid in dihedral space reproduces the full-scan torsion parameters with a
number of points that grows roughly linearly in ``d`` rather than as
``(360/h)^d``.  The thesis's recommendation is reproduced here as the default:
draw **without replacement off a d-dimensional grid**.

Three modes are provided.

``grid-random`` (default)
    Uniform without replacement over the nodes of a d-dimensional grid of
    step ``grid_step_deg``.  This is the thesis's "gridded random sampling".
    The grid enforces a minimum spread between points (the thesis's own
    justification for gridding) and makes de-duplication exact.

``sobol``
    A scrambled Sobol' low-discrepancy sequence, **snapped to the same grid**
    and de-duplicated, to test the hypothesis that a better-spread point set
    converges in fewer points.  Snapping keeps the two modes comparable:
    they draw from exactly the same candidate set, only in a different order.

``continuous-random``
    Uniform on the torus with no grid at all.  Useful to check that the grid
    discretisation is not itself the error floor.

Everything is wrapped to the canonical half-open interval ``[-180, 180)``
with :func:`parametrizani2.types.wrap_deg`, so ``+180`` and ``-180`` are one
node and can never be drawn twice.

Reproducibility
---------------
Every mode is a pure function of ``(mode, d, grid_step_deg, seed)`` and of
the set of points already marked used.  In particular the *sequence* of
points is independent of ``batch_size``: drawing 20 points as 5 batches of 4
gives the same 20 points, in the same order, as drawing them one at a time.
This is asserted by a test and is what makes a resumed run reproducible.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import wrap_deg

__all__ = [
    "SamplingSettings",
    "SamplerExhausted",
    "Sampler",
    "AliasReport",
    "alias_report",
    "check_identifiable",
    "coarsest_alias_free_step",
    "grid_axis",
    "full_grid",
    "snap_to_grid",
    "MODES",
]

logger = logging.getLogger(__name__)

#: Modes understood by :class:`Sampler`.
MODES = ("grid-random", "sobol", "continuous-random")


# --------------------------------------------------------------------------
# grid helpers (also used by the convergence test and the ground-truth grids)
# --------------------------------------------------------------------------


def grid_axis(step_deg: float) -> np.ndarray:
    """Return the canonical 1-D grid ``[-180, -180+step, ..., 180-step]``.

    ``360 / step_deg`` must be an integer, otherwise the grid would not close
    on the circle and the node set would not be periodic.
    """
    if float(step_deg) <= 0.0:
        raise ValueError(f"grid step must be positive, got {step_deg}")
    n = 360.0 / float(step_deg)
    if abs(n - round(n)) > 1e-9:
        raise ValueError(
            f"grid step {step_deg} deg does not divide 360 deg; "
            "the grid would not close on the circle"
        )
    n = int(round(n))
    if n < 2:
        raise ValueError(f"grid step {step_deg} deg gives only {n} node(s)")
    return -180.0 + float(step_deg) * np.arange(n, dtype=float)


def full_grid(d: int, step_deg: float) -> np.ndarray:
    """All ``(360/step)**d`` grid nodes as an ``(N, d)`` array of degrees.

    Nodes are laid out in C order (the *last* dihedral varies fastest), which
    is the layout :class:`Sampler` uses for linear node indices and the one
    the ground-truth grids are stored in.
    """
    axis = grid_axis(step_deg)
    mesh = np.meshgrid(*([axis] * int(d)), indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def snap_to_grid(points, step_deg: float) -> np.ndarray:
    """Snap angles (degrees) to the nearest node of the canonical grid."""
    axis = grid_axis(step_deg)
    n = axis.size
    x = wrap_deg(points)
    idx = np.rint((x + 180.0) / float(step_deg)).astype(int) % n
    return axis[idx]


# --------------------------------------------------------------------------
# grid / basis identifiability
# --------------------------------------------------------------------------
#
# The grid *step* decides which Fourier terms the fit can even tell apart,
# independently of the basis. Derived and measured by Agent B on the
# ``ref_3d.dat`` reference surface; this module enforces it so a coarse step
# can never silently cost rank.
#
# On the nodes ``phi_k = -180 + k*h``:
#
#   n*h = 0 (mod 180)  ->  sin(n*phi) = 0 at *every* node: the phase of
#                          periodicity n is unidentifiable (one lost column
#                          per parameter set, no matter how many points are
#                          added).
#   n*h = 0 (mod 360)  ->  cos(n*phi) = (-1)^n at every node: the cosine
#                          column *is* the constant column.
#   (n -+ n')*h = 0 (mod 360)
#                      ->  the columns of n and n' coincide (up to the sign
#                          of the sine), so both are dependent.
#
# Worked examples, which reproduce Agent B's measured ranks exactly:
#   h = 30, N = {1,2,3,4,6}: sin(6 phi) = 0. One lost column per quartet.
#   h = 60, N = {1,2,3,4,6}: sin(3 phi) = 0, sin(6 phi) = 0,
#       cos(6 phi) = const, and cos(4 phi) = cos(2 phi) (because 2+4 = 6 and
#       6*60 = 360). Five of the ten per-quartet columns go, leaving the
#       identifiable dimension 1 + 5d -- the rank 16 measured for d = 3.


def _is_multiple(value: float, base: float, tol: float = 1e-9) -> bool:
    """True when ``value`` is an integer multiple of ``base``."""
    r = float(value) / float(base)
    return abs(r - round(r)) < tol


@dataclass(frozen=True)
class AliasReport:
    """Which basis columns a given grid step cannot distinguish."""

    step_deg: float
    periodicities: Tuple[int, ...]
    #: ``sin(n*phi)`` is identically zero on the grid: the phase of n is lost
    sin_vanishes: Tuple[int, ...] = ()
    #: ``cos(n*phi)`` is constant on the grid: collinear with the constant
    cos_is_constant: Tuple[int, ...] = ()
    #: ``(n, n', "sum"|"diff")`` whose cos/sin columns coincide
    collinear_pairs: Tuple[Tuple[int, int, str], ...] = ()

    @property
    def clean(self) -> bool:
        """True when the grid supports every term of the basis."""
        return not (
            self.sin_vanishes or self.cos_is_constant or self.collinear_pairs
        )

    @property
    def lost_columns_per_set(self) -> int:
        """How many columns per parameter set become dependent.

        A collinear *pair* costs two columns (its cosine and its sine), a
        vanishing sine or a constant cosine one each.  This is an upper bound
        on the recoverable rank loss, and is exact for the cases above.
        """
        return (
            len(self.sin_vanishes)
            + len(self.cos_is_constant)
            + 2 * len(self.collinear_pairs)
        )

    def message(self) -> str:
        if self.clean:
            return (
                f"grid step {self.step_deg:g} deg supports every periodicity in "
                f"{self.periodicities}"
            )
        parts: List[str] = []
        for n in self.sin_vanishes:
            parts.append(f"sin({n}*phi) is 0 at every node (phase of n={n} is lost)")
        for n in self.cos_is_constant:
            parts.append(f"cos({n}*phi) is constant (collinear with the constant term)")
        for n, m, kind in self.collinear_pairs:
            rel = "+" if kind == "sum" else "-"
            parts.append(
                f"n={n} and n={m} span the same column ({n}{rel}{m} aliases at "
                f"this step)"
            )
        return (
            f"grid step {self.step_deg:g} deg ALIASES the basis "
            f"{self.periodicities}: " + "; ".join(parts)
            + f". That costs {self.lost_columns_per_set} column(s) per parameter "
            "set and no number of extra points can recover them. Use a finer "
            f"step (the coarsest alias-free step for this basis is "
            f"{coarsest_alias_free_step(self.periodicities)} deg)."
        )


def alias_report(step_deg: float, periodicities: Sequence[int]) -> AliasReport:
    """Analyse which terms of ``periodicities`` a ``step_deg`` grid aliases.

    Pure arithmetic on the step -- no matrices, no data.  See the module
    comment above for the three rules and their derivation.
    """
    ns = tuple(sorted({int(n) for n in periodicities}))
    grid_axis(step_deg)  # validates that the step closes on the circle
    h = float(step_deg)

    sin_zero = tuple(n for n in ns if n > 0 and _is_multiple(n * h, 180.0))
    cos_const = tuple(n for n in ns if n > 0 and _is_multiple(n * h, 360.0))
    pairs: List[Tuple[int, int, str]] = []
    for i, n in enumerate(ns):
        for m in ns[i + 1:]:
            if _is_multiple((m - n) * h, 360.0):
                pairs.append((n, m, "diff"))
            elif _is_multiple((m + n) * h, 360.0):
                pairs.append((n, m, "sum"))
    return AliasReport(
        step_deg=h,
        periodicities=ns,
        sin_vanishes=sin_zero,
        cos_is_constant=cos_const,
        collinear_pairs=tuple(pairs),
    )


def coarsest_alias_free_step(periodicities: Sequence[int]) -> float:
    """The coarsest step dividing 360 that aliases none of ``periodicities``.

    For the default ``gaff`` basis ``{1,2,3,4,6}`` this is **24 deg**; the
    package default of 15 deg is comfortably inside it, while 30 deg (which
    kills the ``n = 6`` phase) and 60 deg (which collapses the basis to
    ``1 + 5d`` columns) are outside.
    """
    candidates = [
        h
        for h in (
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0, 18.0,
            20.0, 24.0, 30.0, 36.0, 40.0, 45.0, 60.0, 72.0, 90.0, 120.0, 180.0,
        )
        if alias_report(h, periodicities).clean
    ]
    if not candidates:
        raise ValueError(f"no grid step supports the basis {tuple(periodicities)}")
    return max(candidates)


def check_identifiable(
    step_deg: float,
    periodicities: Sequence[int],
    on_alias: str = "warn",
    context: str = "sampling grid",
) -> AliasReport:
    """Warn (default) or raise when a grid step aliases the basis.

    ``on_alias`` is ``"warn"`` or ``"raise"``.  There is deliberately no
    ``"ignore"``: losing a periodicity to the grid is exactly the kind of
    thing that must never happen quietly.
    """
    if on_alias not in ("warn", "raise"):
        raise ValueError(
            f"on_alias must be 'warn' or 'raise', got {on_alias!r} "
            "(aliasing is never ignored silently)"
        )
    report = alias_report(step_deg, periodicities)
    if not report.clean:
        msg = f"{context}: {report.message()}"
        if on_alias == "raise":
            raise ValueError(msg)
        logger.warning("%s", msg)
    return report


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplingSettings:
    """Every sampling knob, explicit and recorded with the run.

    Attributes
    ----------
    mode
        ``"sobol"`` (default), ``"grid-random"`` or ``"continuous-random"``.

        **The default changed in pre-audit item 8**, on the evidence of five
        molecules (butane d=1, 1-butanol d=2, CH3CH2SSCH2OH d=3, and the two
        unseen molecules acetanilide d=2 and ethylene glycol d=3), two design
        modes, three model-selection tolerances and 10 seeds each: 42 cells,
        391 matched ``(N, cell)`` comparisons, scored against the full ANI-2x
        grid.  On the grids of 2026-11-24 ``sobol`` won the mean of **every
        one of the 42 cells** and 348 of the 391 points, and not one of the
        43 adverse points exceeded 1.4 standard errors of the difference --
        better or equal everywhere, which is the condition the owner set
        for making it the default.  Re-measured on the current grids
        (2026-12-10, ``reports/data/remeasure_item8_defaults_decision.json``)
        it is better or equal in **41 of 42** cell means, all 14 at the
        default ``cv_tol``, and none of the 38 adverse points among 402 is
        resolved (twice the standard error).  The one adverse cell is
        1-butanol ``nominal`` at ``cv_tol`` 0.05, +0.0032 kcal/mol, so the
        "every cell" condition is not met as written; ``sobol`` stays the
        default by owner decision (2026-12-10).  On the 2026-11-24 grids
        the advantage was 0.01-0.48 kcal/mol, largest in ``shared``.  On the
        current grids the cell means favour ``sobol`` by up to 0.37
        kcal/mol (``nominal``) and up to 0.31 in ``shared``, the design mode
        that actually ships, where all 21 cells favour it.

        Two honest caveats, both in ``reports/changes/item8_defaults.md``:
        at ``d = 3`` the advantage (0.05-0.10) is **below the 0.12 kcal/mol
        reference noise floor** of the d=3 grids, so it is not resolved there
        on its own -- the case rests on the consistency of the sign across
        d=1, d=2 and d=3; and the thesis's ``2/4/6 * d * nmax`` point-count
        guidelines were measured with **gridded random**, which is why
        ``"grid-random"`` remains a first-class documented option: it is the
        mode that reproduces Hopkins.
    grid_step_deg
        Grid step in degrees, default **15**, i.e. 24 nodes per dimension.
        The thesis used 5 deg (72 nodes) for 1-butanol and 20 deg (18 nodes)
        for the sulphur system and saw the same convergence behaviour, so the
        step is not critical; 15 deg is fine enough that grid discretisation
        is not the error floor and coarse enough that the node set stays small
        (``24**3 = 13,824`` for ``d = 3``).  Ignored by ``continuous-random``.
    seed
        Master seed.  The whole point sequence is a pure function of it.
    batch_size
        Default number of points returned by :meth:`Sampler.next_batch`;
        points inside a batch are independent and are computed in parallel.
        Default 4.
    dedup_tol_deg
        Two points closer than this on the torus are the same point.
        Default ``1e-6`` (matches ``FitSettings.dedup_tol_deg``).
    sobol_scramble
        Scramble the Sobol' sequence (default True).  An unscrambled Sobol'
        sequence always starts at the origin, which would put the first point
        at ``(-180, ..., -180)`` in every run.
    sobol_chunk
        How many Sobol' points are generated at a time.  Fixed (not tied to
        ``batch_size``) so that the point sequence is batch-size independent.
    perm_max_nodes
        Grid node counts up to this value use an explicit random permutation
        (exact, O(1) per draw, batch-size independent).  Above it the sampler
        falls back to rejection sampling, which is still without replacement
        but whose draw sequence is only reproducible for an identical call
        history.  Default 5,000,000 (``d = 5`` at 15 deg is 7.9 M nodes).
    basis_periodicities
        The periodicities the fit will use, so that the step can be checked
        for aliasing (see :func:`alias_report`).  Default is the ``gaff``
        basis ``{1,2,3,4,6}``, matching ``FitSettings.periodicities``.
    on_alias
        ``"warn"`` (default) or ``"raise"`` when the step aliases one of
        ``basis_periodicities``.  There is no silent option.
    """

    #: pre-audit item 8: ``sobol`` is better or equal in 41 of 42 measured
    #: cells on the current grids (all 14 at the default ``cv_tol``) and is
    #: never resolvedly worse at any ``N``.  ``grid-random`` reproduces
    #: Hopkins and stays supported.
    mode: str = "sobol"
    grid_step_deg: float = 15.0
    seed: int = 0
    batch_size: int = 4
    dedup_tol_deg: float = 1e-6
    sobol_scramble: bool = True
    sobol_chunk: int = 64
    perm_max_nodes: int = 5_000_000
    basis_periodicities: Tuple[int, ...] = (1, 2, 3, 4, 6)
    on_alias: str = "warn"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(
                f"unknown sampling mode {self.mode!r}; expected one of {MODES}"
            )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.mode != "continuous-random":
            grid_axis(self.grid_step_deg)  # validates the step
            # a coarse step can cost the fit a whole periodicity; never quietly
            check_identifiable(
                self.grid_step_deg,
                self.basis_periodicities,
                on_alias=self.on_alias,
                context=f"{self.mode} sampling grid",
            )


class SamplerExhausted(RuntimeError):
    """Raised when a without-replacement sampler has no candidate left."""


# --------------------------------------------------------------------------
# the sampler
# --------------------------------------------------------------------------


class Sampler:
    """Draw target points in ``d``-dimensional dihedral space.

    Parameters
    ----------
    d
        Number of torsions being driven simultaneously.
    settings
        A :class:`SamplingSettings`; the default instance is the thesis
        recommendation (``grid-random``, 15 deg).

    Notes
    -----
    * Grid modes are **without replacement**: a node is never returned twice,
      not even across a resume (see :meth:`mark_used`).
    * ``continuous-random`` cannot repeat a point except with probability
      zero, but is still checked against ``dedup_tol_deg``.
    * Nothing here does any chemistry; a target is just a vector of angles.
    """

    def __init__(self, d: int, settings: Optional[SamplingSettings] = None) -> None:
        if int(d) < 1:
            raise ValueError("d must be >= 1")
        self.d = int(d)
        self.settings = settings or SamplingSettings()

        self._used_idx: set = set()                # linear grid indices handed out
        self._used_points: List[np.ndarray] = []   # continuous-mode de-duplication
        self._offgrid_used: int = 0                # marked-used, not a grid node
        self._n_drawn: int = 0
        self._sobol_consumed: int = 0
        self._sobol_duplicates: int = 0

        if self.settings.mode == "continuous-random":
            self.n_nodes_per_dim = 0
            self.n_nodes = 0
            self._axis = np.zeros(0)
        else:
            axis = grid_axis(self.settings.grid_step_deg)
            self.n_nodes_per_dim = int(axis.size)
            self.n_nodes = int(self.n_nodes_per_dim ** self.d)
            self._axis = axis

        self._rng = np.random.default_rng(self.settings.seed)
        self._perm: Optional[np.ndarray] = None
        self._perm_pos = 0
        self._sobol = None
        self._sobol_buffer: List[np.ndarray] = []

        if (
            self.settings.mode == "grid-random"
            and self.n_nodes <= self.settings.perm_max_nodes
        ):
            self._perm = self._rng.permutation(self.n_nodes)

    # ---------------------------------------------------------------- state

    @property
    def n_drawn(self) -> int:
        """How many points this sampler has handed out."""
        return self._n_drawn

    @property
    def n_used(self) -> int:
        """How many candidates are consumed (drawn + marked used on resume)."""
        if self.settings.mode == "continuous-random":
            return len(self._used_points)
        return len(self._used_idx)

    @property
    def remaining(self) -> Optional[int]:
        """Candidates left, or ``None`` for the continuous (infinite) mode."""
        if self.settings.mode == "continuous-random":
            return None
        return self.n_nodes - len(self._used_idx)

    @property
    def exhausted(self) -> bool:
        """True when a without-replacement mode has nothing left to give."""
        rem = self.remaining
        return rem is not None and rem <= 0

    def state(self) -> Dict[str, object]:
        """A small JSON-friendly dict for logging and the run record."""
        return {
            "mode": self.settings.mode,
            "d": self.d,
            "grid_step_deg": self.settings.grid_step_deg,
            "seed": self.settings.seed,
            "n_nodes": self.n_nodes,
            "n_nodes_per_dim": self.n_nodes_per_dim,
            "n_drawn": self._n_drawn,
            "n_used": self.n_used,
            "remaining": self.remaining,
            "offgrid_used": self._offgrid_used,
            "sobol_consumed": self._sobol_consumed,
            "sobol_duplicates": self._sobol_duplicates,
        }

    # ------------------------------------------------------------ bookkeeping

    def _linear_index(self, point: Sequence[float]) -> int:
        idx = (
            np.rint(
                (wrap_deg(np.asarray(point, dtype=float)) + 180.0)
                / float(self.settings.grid_step_deg)
            ).astype(int)
            % self.n_nodes_per_dim
        )
        return int(
            np.ravel_multi_index(
                tuple(int(i) for i in idx), (self.n_nodes_per_dim,) * self.d
            )
        )

    def _point_from_index(self, i: int) -> Tuple[float, ...]:
        sub = np.unravel_index(int(i), (self.n_nodes_per_dim,) * self.d)
        return tuple(float(self._axis[int(k)]) for k in np.atleast_1d(sub))

    def mark_used(self, targets: Iterable[Sequence[float]]) -> int:
        """Declare targets as already computed, so they are never drawn again.

        This is how a resumed run avoids repeating a reference calculation.
        Points that are **not** grid nodes (for instance because the run was
        resumed with a different ``grid_step_deg``, or the stored points came
        from ``continuous-random``) are counted in ``offgrid_used`` and
        logged, never silently ignored.

        Returns
        -------
        int
            How many targets were recognised as grid nodes.
        """
        n_on_grid = 0
        n_offgrid_before = self._offgrid_used
        for t in targets:
            arr = wrap_deg(np.asarray(t, dtype=float))
            if arr.shape != (self.d,):
                raise ValueError(
                    f"target {t!r} has shape {arr.shape} but sampler is d={self.d}"
                )
            self._used_points.append(arr)
            if self.settings.mode == "continuous-random":
                continue
            snapped = snap_to_grid(arr, self.settings.grid_step_deg)
            if float(np.max(np.abs(wrap_deg(snapped - arr)))) > 1e-6:
                self._offgrid_used += 1
                continue
            self._used_idx.add(self._linear_index(arr))
            n_on_grid += 1
        if self._offgrid_used > n_offgrid_before:
            logger.warning(
                "sampler: %d of the points marked used are not nodes of the "
                "%.3f deg grid; they are excluded from the no-replacement "
                "bookkeeping and could be drawn again",
                self._offgrid_used - n_offgrid_before,
                self.settings.grid_step_deg,
            )
        return n_on_grid

    # ----------------------------------------------------------------- draws

    def next_batch(self, b: Optional[int] = None) -> List[Tuple[float, ...]]:
        """Return the next ``b`` target points (default ``settings.batch_size``).

        A *partial* batch is returned without complaint when fewer than ``b``
        candidates remain; the caller simply sees a shorter list (and a
        warning is logged).  Only a completely exhausted sampler raises.

        Raises
        ------
        SamplerExhausted
            If a without-replacement mode has no candidate left at all.
        """
        b = int(self.settings.batch_size if b is None else b)
        if b < 1:
            raise ValueError("batch size must be >= 1")
        if self.exhausted:
            raise SamplerExhausted(
                f"{self.settings.mode} sampler exhausted: all {self.n_nodes} nodes "
                f"of the {self.settings.grid_step_deg} deg grid in d={self.d} are used"
            )
        if self.settings.mode == "grid-random":
            out = self._draw_grid_random(b)
        elif self.settings.mode == "sobol":
            out = self._draw_sobol(b)
        else:
            out = self._draw_continuous(b)
        self._n_drawn += len(out)
        return out

    def next_point(self) -> Tuple[float, ...]:
        """Convenience wrapper: draw exactly one point."""
        batch = self.next_batch(1)
        if not batch:
            raise SamplerExhausted("no candidate left")
        return batch[0]

    # -- grid-random ------------------------------------------------------

    def _draw_grid_random(self, b: int) -> List[Tuple[float, ...]]:
        out: List[Tuple[float, ...]] = []
        if self._perm is not None:
            while len(out) < b and self._perm_pos < self._perm.size:
                i = int(self._perm[self._perm_pos])
                self._perm_pos += 1
                if i in self._used_idx:
                    continue
                self._used_idx.add(i)
                out.append(self._point_from_index(i))
            return out
        # fallback for very large node counts: rejection sampling
        attempts = 0
        max_attempts = 200 * b + 1000
        while len(out) < b and attempts < max_attempts:
            attempts += 1
            i = int(self._rng.integers(self.n_nodes))
            if i in self._used_idx:
                continue
            self._used_idx.add(i)
            out.append(self._point_from_index(i))
        if len(out) < b:
            logger.warning(
                "grid-random rejection sampling returned %d of %d requested points "
                "after %d attempts (grid %.1f%% consumed)",
                len(out),
                b,
                attempts,
                100.0 * len(self._used_idx) / max(self.n_nodes, 1),
            )
        return out

    # -- sobol ------------------------------------------------------------

    def _ensure_sobol(self):
        if self._sobol is None:
            from scipy.stats import qmc

            self._sobol = qmc.Sobol(
                d=self.d, scramble=self.settings.sobol_scramble, seed=self.settings.seed
            )
        return self._sobol

    def _draw_sobol(self, b: int) -> List[Tuple[float, ...]]:
        import warnings

        engine = self._ensure_sobol()
        out: List[Tuple[float, ...]] = []
        chunk = max(int(self.settings.sobol_chunk), 1)
        max_chunks = 1 + int(math.ceil((50 * b + 200) / chunk))
        chunks_drawn = 0
        while len(out) < b:
            while self._sobol_buffer and len(out) < b:
                u = self._sobol_buffer.pop(0)
                self._sobol_consumed += 1
                idx = np.minimum(
                    (np.asarray(u) * self.n_nodes_per_dim).astype(int),
                    self.n_nodes_per_dim - 1,
                )
                i = int(
                    np.ravel_multi_index(
                        tuple(int(k) for k in np.atleast_1d(idx)),
                        (self.n_nodes_per_dim,) * self.d,
                    )
                )
                if i in self._used_idx:
                    self._sobol_duplicates += 1
                    continue
                self._used_idx.add(i)
                out.append(self._point_from_index(i))
            if len(out) >= b:
                break
            if chunks_drawn >= max_chunks or self.exhausted:
                break
            with warnings.catch_warnings():
                # scipy warns when the number of points is not a power of two;
                # fixed chunks are deliberate (batch-size independence)
                warnings.simplefilter("ignore")
                pts = engine.random(chunk)
            self._sobol_buffer.extend(list(np.atleast_2d(pts)))
            chunks_drawn += 1
        if len(out) < b:
            logger.warning(
                "sobol sampler returned %d of %d requested points "
                "(%d duplicate snaps so far, grid %.1f%% consumed)",
                len(out),
                b,
                self._sobol_duplicates,
                100.0 * len(self._used_idx) / max(self.n_nodes, 1),
            )
        return out

    # -- continuous-random ------------------------------------------------

    def _draw_continuous(self, b: int) -> List[Tuple[float, ...]]:
        out: List[Tuple[float, ...]] = []
        tol = self.settings.dedup_tol_deg
        attempts = 0
        max_attempts = 100 * b + 100
        while len(out) < b and attempts < max_attempts:
            attempts += 1
            p = wrap_deg(self._rng.uniform(-180.0, 180.0, self.d))
            if self._used_points:
                known = np.asarray(self._used_points)
                if float(np.min(np.max(np.abs(wrap_deg(known - p)), axis=1))) <= tol:
                    continue
            self._used_points.append(p)
            out.append(tuple(float(x) for x in p))
        if len(out) < b:
            logger.warning(
                "continuous-random sampler returned %d of %d requested points "
                "after %d attempts", len(out), b, attempts,
            )
        return out
