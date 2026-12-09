"""
The active loop: choose points, compute them, refit, test convergence.

One iteration is

    sampler  ->  next batch of target points phi*
    geometry ->  a starting structure at phi*
    reference->  constrained optimization holding all d dihedrals  -> E_ref
    mm       ->  restrained minimization with the fitted torsions zeroed -> E_MM
    store    ->  append the point (failures included) durably
    fitter   ->  refit analytically, CV RMSE
    monitor  ->  convergence test on the full grid

Seams for Phase 2
-----------------
Agent A is benchmarking conformer generation and Agent B is writing the
production fitting engine, so the three expensive stages and the fit are
behind **narrow protocols** with working defaults:

=========================  =================================  ==================
protocol                   one method                         Phase 2 module
=========================  =================================  ==================
:class:`GeometrySource`    ``geometry_at(target, hint)``      ``conformers.py``
:class:`ReferenceEngine`   ``optimize(target, positions)``    ``reference.py``
:class:`MMEngine`          ``minimize(target, positions)``    ``mm.py``
:class:`Fitter`            ``fit(points)`` / ``evaluate(..)``  ``fitting.py``
=========================  =================================  ==================

Swapping a real module in is a one-line change at the call site: build a
:class:`PointComputer` from the three engines and pass the real
:class:`Fitter` to :class:`ActiveLoop`.  Nothing else in this file knows any
chemistry.  :class:`SyntheticSurface` implements all three engine protocols
analytically so the loop is runnable and testable with no backends at all,
and :class:`MinimalLLSFitter` is a deliberately small least-squares fit whose
only job is to drive the convergence test -- it is **not** a second
production fitter (no nested term-set selection, no ``shared`` instance sums,
no symmetric phase mode, no ``v1`` compatibility: those are Agent B's).

No silent failures
------------------
A point whose geometry generation, reference optimization or MM minimization
fails -- including an unexpected exception -- is stored with ``ok=False`` and
a reason string, counted in the failure summary, reported, and **excluded
from every fit**.  Nothing is ever fitted as NaN or as a garbage number.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import numpy as np

from .sampling import (
    Sampler,
    SamplerExhausted,
    SamplingSettings,
    check_identifiable,
    full_grid,
)
from .store import PointStore
from .types import (
    FitResult,
    FitSettings,
    FitTerm,
    ParameterSet,
    SamplePoint,
    periodic_distance,
    wrap_deg,
)

__all__ = [
    "GeometryHint",
    "ReferenceOutcome",
    "MMOutcome",
    "GeometrySource",
    "ReferenceEngine",
    "MMEngine",
    "Fitter",
    "PointComputer",
    "compute_points",
    "angles_for_point",
    "evaluate_correction_on_angles",
    "MinimalLLSFitter",
    "ProductionFitter",
    "make_fitter",
    "ConvergenceSettings",
    "ConvergenceState",
    "ConvergenceMonitor",
    "HeldOutSettings",
    "HeldOutSplit",
    "HeldOutState",
    "HeldOutMonitor",
    "HeldOutLeak",
    "assert_no_leak",
    "heldout_rmse",
    "RECOMMENDED_POINT_BUDGET_FACTOR",
    "ActiveLoopSettings",
    "IterationRecord",
    "DriverResult",
    "ActiveLoop",
    "SyntheticSurface",
]

logger = logging.getLogger(__name__)


# ==========================================================================
# narrow interfaces to the expensive stages
# ==========================================================================


@dataclass
class GeometryHint:
    """An already-computed neighbour, for warm-start ("gentle twisting").

    The driver can hand the geometry source the nearest point it has already
    optimized, measured with :func:`parametrizani2.types.periodic_distance`.
    Sources are free to ignore it.
    """

    target: Tuple[float, ...]
    positions: np.ndarray
    distance_deg: float = float("nan")


@dataclass
class ReferenceOutcome:
    """Result of one constrained reference (ML/QM) optimization."""

    ok: bool
    e_ref: Optional[float] = None               # kcal/mol, absolute
    positions: Optional[np.ndarray] = None      # (natoms, 3) Angstrom
    angles: Optional[Tuple[float, ...]] = None  # achieved, degrees
    #: Angle of EVERY torsion instance, measured on the relaxed reference
    #: geometry, keyed by index into the ``TorsionInstance`` list.  Needed for
    #: an ``angle_source="ref"`` fit; the MM side fills the corresponding
    #: typed field on ``SamplePoint``.
    angles_instances: Optional[Dict[int, float]] = None
    reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MMOutcome:
    """Result of one restrained MM minimization with the torsions zeroed."""

    ok: bool
    e_mm: Optional[float] = None                 # kcal/mol, restraint REMOVED
    e_restraint: Optional[float] = None          # kcal/mol, diagnostic
    positions: Optional[np.ndarray] = None
    angles: Optional[Tuple[float, ...]] = None
    angles_instances: Optional[Dict[int, float]] = None
    reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


class GeometrySource(Protocol):
    """Produce a starting structure at a target point in dihedral space."""

    name: str

    def geometry_at(
        self, target: Sequence[float], hint: Optional[GeometryHint] = None
    ) -> np.ndarray:
        """Return ``(natoms, 3)`` positions in Angstrom at ``target``.

        Raise any exception to signal failure; the driver turns it into a
        stored ``ok=False`` point with the exception text as the reason.
        """
        ...


class ReferenceEngine(Protocol):
    """Constrained reference optimization holding all ``d`` dihedrals."""

    name: str

    def optimize(
        self, target: Sequence[float], positions: np.ndarray
    ) -> ReferenceOutcome:
        ...


class MMEngine(Protocol):
    """Restrained MM minimization with the fitted torsions zeroed.

    An engine may also expose a truthy ``accepts_extra_starts`` attribute.
    :class:`PointComputer` then calls ``minimize(target, positions,
    extra_starts=[(label, positions), ...])`` with the reference-relaxed
    geometry and every other usable generator candidate, and the engine
    returns the lowest restrained minimum it finds among them
    (``mm.MMSettings.mm_starts = "all_available"``).  An engine without the
    attribute is called exactly as below.
    """

    name: str

    def minimize(self, target: Sequence[float], positions: np.ndarray) -> MMOutcome:
        ...


class Fitter(Protocol):
    """Analytic refit plus analytic evaluation of the fitted correction.

    ``evaluate`` is what the convergence test needs: the fitted torsion
    correction on an arbitrary ``(M, d)`` array of driven-dihedral values,
    with no new chemistry.  **It is not always available**: a ``shared``-mode
    fit sums over torsion instances whose angles only exist on a relaxed
    geometry, so there is no such thing as its value at an uncomputed grid
    node (DESIGN 5.2).  ``supports_grid_evaluation`` says which it is, and
    ``evaluate`` raises rather than returning a nominal-mode lookalike.

    ``correction_on_points`` is what the **held-out** stop needs: the same
    exported correction at points that *were* computed, where every instance
    angle is known.  Every fitter can do that in every design mode, which is
    the whole reason the held-out rule generalises where the grid metric does
    not.
    """

    @property
    def n_free_params(self) -> int:
        """Number of free linear parameters (sets ``n_min``)."""
        ...

    @property
    def supports_grid_evaluation(self) -> bool:
        """True when :meth:`evaluate` is meaningful on an arbitrary grid."""
        ...

    def fit(self, points: Sequence[SamplePoint]) -> FitResult:
        ...

    def evaluate(self, fit: FitResult, angles_deg: np.ndarray) -> np.ndarray:
        ...

    def correction_on_points(
        self, fit: FitResult, points: Sequence[SamplePoint]
    ) -> np.ndarray:
        """The exported correction at each of ``points``, in the fitted mode."""
        ...


# ==========================================================================
# computing one point
# ==========================================================================


class PointComputer:
    """Glue the three expensive stages into ``target -> SamplePoint``.

    This is the only object shipped to a worker process, so it must be
    constructible there: pass a *factory* to :class:`ActiveLoop` when running
    in parallel (see :func:`compute_points`).
    """

    def __init__(
        self,
        geometry: GeometrySource,
        reference: ReferenceEngine,
        mm: MMEngine,
        strategy: Optional[str] = None,
    ) -> None:
        self.geometry = geometry
        self.reference = reference
        self.mm = mm
        self.strategy = strategy or getattr(geometry, "name", "unknown")

    def compute(
        self,
        point_id: int,
        target: Sequence[float],
        hint: Optional[GeometryHint] = None,
    ) -> SamplePoint:
        """Compute one point.  Never raises: failures come back as data."""
        t0 = time.time()
        tgt = tuple(float(x) for x in wrap_deg(np.asarray(target, dtype=float)))
        point = SamplePoint(point_id=int(point_id), target=tgt, strategy=self.strategy)

        try:
            positions = self.geometry.geometry_at(tgt, hint)
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            point.ok = False
            point.reason = f"geometry:{type(exc).__name__}: {exc}"
            point.wall_time = time.time() - t0
            return point
        if positions is None:
            point.ok = False
            point.reason = "geometry:returned None"
            point.wall_time = time.time() - t0
            return point

        # A generator may expose diagnostics about the geometry it chose -
        # most importantly ``branch_gap``, the energy gap to the lowest branch
        # found at this target, which is the metric the Phase 1 benchmark
        # showed to be decisive for conformer quality (DESIGN section 4.1) and
        # which is free at every multi-start point.  ``GeometrySource`` returns
        # only coordinates, so it is pulled off the generator here, duck-typed
        # and strictly optional.
        gen_meta = getattr(getattr(self.geometry, "last_result", None), "meta", None)
        if isinstance(gen_meta, dict):
            point.meta.update(
                {f"gen_{k}": v for k, v in gen_meta.items()
                 if isinstance(v, (int, float, str, bool, type(None)))}
            )

        try:
            ref = self.reference.optimize(tgt, np.asarray(positions, dtype=float))
        except Exception as exc:  # noqa: BLE001
            point.ok = False
            point.reason = f"reference:{type(exc).__name__}: {exc}"
            point.wall_time = time.time() - t0
            return point
        point.e_ref = ref.e_ref
        point.angles_ref = ref.angles
        point.geom_ref = ref.positions
        point.meta.update({f"ref_{k}": v for k, v in (ref.meta or {}).items()})
        if ref.angles_instances is not None:
            # stored as a position-keyed list: store._jsonable stringifies dict keys
            point.meta["ref_angles_instances"] = [
                ref.angles_instances[i] for i in sorted(ref.angles_instances)
            ]
        if not ref.ok:
            point.ok = False
            point.reason = f"reference:{ref.reason or 'not converged'}"
            point.wall_time = time.time() - t0
            return point

        try:
            extra = (
                self._extra_mm_starts(positions, ref)
                if getattr(self.mm, "accepts_extra_starts", False)
                else None
            )
            if extra is None:
                mm = self.mm.minimize(tgt, np.asarray(positions, dtype=float))
            else:
                mm = self.mm.minimize(
                    tgt, np.asarray(positions, dtype=float), extra_starts=extra
                )
        except Exception as exc:  # noqa: BLE001
            point.ok = False
            point.reason = f"mm:{type(exc).__name__}: {exc}"
            point.wall_time = time.time() - t0
            return point
        point.e_mm = mm.e_mm
        point.e_mm_restraint = mm.e_restraint
        point.angles_mm = mm.angles
        point.geom_mm = mm.positions
        point.angles_instances = mm.angles_instances
        point.meta.update({f"mm_{k}": v for k, v in (mm.meta or {}).items()})
        if not mm.ok:
            point.ok = False
            point.reason = f"mm:{mm.reason or 'not converged'}"
            point.wall_time = time.time() - t0
            return point

        if point.e_ref is None or point.e_mm is None:
            point.ok = False
            point.reason = "energies:missing"
        elif not (math.isfinite(point.e_ref) and math.isfinite(point.e_mm)):
            point.ok = False
            point.reason = "energies:non-finite"
        else:
            point.ok = True
            point.reason = ""
        point.wall_time = time.time() - t0
        return point

    def _extra_mm_starts(
        self, positions: np.ndarray, ref: "ReferenceOutcome"
    ) -> List[Tuple[str, np.ndarray]]:
        """Every other start the MM side can be minimised from, labelled.

        The reference-relaxed geometry, then every usable candidate of a
        multi-start generator (the starts the reference side chose among),
        in the generator's order.  The chosen start itself is ``positions``
        and the MM engine drops exact duplicates.  Only built when the MM
        engine says it will use them (``accepts_extra_starts``; see
        ``mm.MMSettings.mm_starts``).
        """
        out: List[Tuple[str, np.ndarray]] = []
        if ref.positions is not None:
            out.append(("reference", np.asarray(ref.positions, dtype=float)))
        last = getattr(self.geometry, "last_result", None)
        for k, cand in enumerate(getattr(last, "candidates", None) or ()):
            P = getattr(cand, "positions", None)
            if not getattr(cand, "ok", False) or P is None:
                continue
            label = getattr(cand, "start_label", "") or str(k)
            out.append((f"candidate:{label}", np.asarray(P, dtype=float)))
        return out


# -- multiprocessing ------------------------------------------------------

_WORKER: Optional[PointComputer] = None


def _init_worker(factory: Callable[[], PointComputer]) -> None:
    """Pool initializer: build one computer per worker, single-threaded.

    ``torch.set_num_threads(1)`` matters: without it every worker spawns as
    many BLAS/ATen threads as there are cores and the pool thrashes.
    """
    global _WORKER
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # pragma: no cover - torch optional
        pass
    _WORKER = factory()


def _worker_compute(task):
    pid, target, hint = task
    if _WORKER is None:  # pragma: no cover - defensive
        raise RuntimeError("worker was not initialised")
    return _WORKER.compute(pid, target, hint)


def compute_points(
    targets: Sequence[Sequence[float]],
    point_ids: Sequence[int],
    computer: Optional[PointComputer] = None,
    computer_factory: Optional[Callable[[], PointComputer]] = None,
    hints: Optional[Sequence[Optional[GeometryHint]]] = None,
    n_workers: int = 1,
    mp_context: str = "spawn",
    chunksize: int = 1,
    pool=None,
) -> List[SamplePoint]:
    """Compute a batch of points, optionally in parallel.

    Parameters
    ----------
    computer
        Used when ``n_workers <= 1``.
    computer_factory
        Picklable zero-argument callable returning a :class:`PointComputer`.
        Required when ``n_workers > 1`` (the engines themselves -- an ANI
        model, an OpenMM context -- are generally not picklable, and building
        them once per worker rather than once per point is the whole point).
    pool
        An existing pool created with :func:`make_pool`, to avoid paying the
        worker start-up cost once per batch.
    """
    if len(targets) != len(point_ids):
        raise ValueError("targets and point_ids must have the same length")
    hints = list(hints) if hints is not None else [None] * len(targets)
    tasks = [
        (int(pid), tuple(float(x) for x in t), h)
        for pid, t, h in zip(point_ids, targets, hints)
    ]
    serial = int(n_workers) <= 1 and pool is None
    if serial:
        comp = computer
        if comp is None:
            if computer_factory is None:
                raise ValueError("need either computer or computer_factory")
            comp = computer_factory()
        return [comp.compute(pid, t, h) for pid, t, h in tasks]

    own_pool = pool is None
    if own_pool:
        pool = make_pool(computer_factory, n_workers, mp_context)
    try:
        return list(pool.imap(_worker_compute, tasks, chunksize=max(1, int(chunksize))))
    finally:
        if own_pool:
            pool.close()
            pool.join()


def compute_target_list(
    targets: Sequence[Sequence[float]],
    computer: Optional[PointComputer] = None,
    computer_factory: Optional[Callable[[], PointComputer]] = None,
    store: Optional[PointStore] = None,
    n_workers: int = 1,
    batch_size: Optional[int] = None,
    mp_context: str = "spawn",
    match_tol_deg: float = 1e-6,
    progress_every: int = 50,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Compute an explicit list of targets, resumably and in parallel.

    This is the path the ground-truth full grids use, so those grids are
    produced by the same driver code the active loop uses (and therefore act
    as an integration test of it).

    Targets already present in ``store`` are **skipped**, failures included:
    a failed point is a result, and silently retrying it would hide it.  Each
    computed point is appended durably before the next batch starts, so the
    job can be killed at any moment and restarted.

    Returns
    -------
    dict
        ``n_requested``, ``n_skipped``, ``n_computed``, ``n_ok``,
        ``n_failed``, ``failure_reasons``, ``wall_time``.
    """
    t0 = time.time()
    todo: List[Tuple[float, ...]] = []
    n_skipped = 0
    for t in targets:
        tt = tuple(float(x) for x in wrap_deg(np.asarray(t, dtype=float)))
        if store is not None and store.has_target(tt, match_tol_deg):
            n_skipped += 1
            continue
        todo.append(tt)

    b = int(batch_size or max(1, int(n_workers) * 4))
    pool = None
    n_ok = 0
    n_failed = 0
    reasons: Dict[str, int] = {}
    computed = 0
    try:
        if int(n_workers) > 1:
            pool = make_pool(computer_factory, int(n_workers), mp_context)
        for start in range(0, len(todo), b):
            chunk = todo[start : start + b]
            base = store.next_point_id() if store is not None else start
            ids = list(range(base, base + len(chunk)))
            pts = compute_points(
                chunk,
                ids,
                computer=computer,
                computer_factory=computer_factory,
                n_workers=int(n_workers),
                pool=pool,
            )
            for p in pts:
                if store is not None:
                    store.append(p)
                computed += 1
                if p.ok:
                    n_ok += 1
                else:
                    n_failed += 1
                    key = p.reason or "unspecified"
                    reasons[key] = reasons.get(key, 0) + 1
            if progress_every and computed % max(1, progress_every) < len(chunk):
                info = {
                    "computed": computed,
                    "todo": len(todo),
                    "n_ok": n_ok,
                    "n_failed": n_failed,
                    "elapsed": time.time() - t0,
                }
                if progress is not None:
                    progress(info)
                else:
                    rate = computed / max(info["elapsed"], 1e-9)
                    logger.info(
                        "%d/%d points (%d ok, %d failed) %.2f pt/s, eta %.1f min",
                        computed, len(todo), n_ok, n_failed, rate,
                        (len(todo) - computed) / max(rate, 1e-9) / 60.0,
                    )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return {
        "n_requested": len(targets),
        "n_skipped": n_skipped,
        "n_computed": computed,
        "n_ok": n_ok,
        "n_failed": n_failed,
        "failure_reasons": reasons,
        "wall_time": time.time() - t0,
    }


def make_pool(
    computer_factory: Callable[[], PointComputer],
    n_workers: int,
    mp_context: str = "spawn",
):
    """Create a worker pool whose workers each hold one PointComputer."""
    import multiprocessing as mp

    if computer_factory is None:
        raise ValueError("a picklable computer_factory is required for n_workers > 1")
    ctx = mp.get_context(mp_context)
    return ctx.Pool(
        processes=int(n_workers), initializer=_init_worker, initargs=(computer_factory,)
    )


# ==========================================================================
# minimal fitter (enough to drive the convergence test, nothing more)
# ==========================================================================


#: fallback chain per ``FitSettings.angle_source``; the correction must be
#: evaluated where the energy it corrects was evaluated (DESIGN section 3.4),
#: and a substitution is always visible because the chain is explicit.
_ANGLE_SOURCE_ORDER = {
    "mm": ("angles_mm", "angles_ref", "target"),
    "ref": ("angles_ref", "angles_mm", "target"),
    "target": ("target",),
}


def angles_for_point(
    point: SamplePoint, d: int, angle_source: str = "mm"
) -> Optional[np.ndarray]:
    """The ``d`` angles of ``point`` to build a design-matrix row from.

    ``mm`` (default) falls back to ``ref`` and then to the requested
    ``target``; ``ref`` falls back the other way; ``target`` never falls
    back.  Returns ``None`` when no usable, finite ``d``-vector exists, so
    the caller excludes the point rather than fitting a guess.
    """
    try:
        order = _ANGLE_SOURCE_ORDER[angle_source]
    except KeyError:
        raise ValueError(
            f"angle_source must be one of {sorted(_ANGLE_SOURCE_ORDER)}, "
            f"got {angle_source!r}"
        ) from None
    for attr in order:
        val = getattr(point, attr, None)
        if val is None:
            continue
        arr = wrap_deg(np.asarray(val, dtype=float))
        if arr.shape == (int(d),) and np.all(np.isfinite(arr)):
            return arr
    return None


def evaluate_correction_on_angles(
    fit: FitResult, quartet_keys: Sequence[str], angles_deg: np.ndarray
) -> np.ndarray:
    """Evaluate a fitted torsion correction on ``(M, d)`` driven angles.

    Works off ``FitResult.parameter_sets`` in the exported AMBER form
    ``pk * (1 + cos(n*phi - phase))``, so it accepts a :class:`FitResult`
    from *any* fitter (including Agent B's engine) without knowing how the
    coefficients were obtained.  The constant ``sum pk`` that the ``(1 + ...)``
    form carries is irrelevant to the convergence test, which compares
    mean-centred surfaces.
    """
    angles = np.atleast_2d(np.asarray(angles_deg, dtype=float))
    if angles.shape[1] != len(quartet_keys):
        raise ValueError(
            f"angles have {angles.shape[1]} columns but {len(quartet_keys)} "
            "quartet keys were given"
        )
    total = np.zeros(angles.shape[0], dtype=float)
    for i, key in enumerate(quartet_keys):
        ps = fit.parameter_sets.get(key)
        if ps is None:
            continue
        total += np.asarray(ps.energy(angles[:, i]), dtype=float)
    return total


class ProductionFitter:
    """Adapter from the :class:`Fitter` protocol to ``fitting.py`` (Agent B).

    This is the fitter the loop uses whenever ``parametrizani2.fitting`` is
    importable, which it now is: it delegates to Agent B's engine and adds
    nothing of its own.

    * :meth:`fit` pulls the angles for ``settings.angle_source`` off each
      usable :class:`~parametrizani2.types.SamplePoint` and calls
      ``fitting.fit_surface``, which runs the real preprocessing, weighting,
      forward-stepwise term selection (``FitSettings.term_search="greedy"``)
      and rank diagnostics.
    * :meth:`evaluate` calls ``fitting.amber_correction`` on the exported
      AMBER parameter sets, so the convergence metric is computed from the
      same terms that will be written to the frcmod.
    * :attr:`n_free_params` is the **full** basis size, not the size of the
      subset the greedy search happens to keep: it sets ``n_min``, i.e. how
      many points must be in hand before fitting at all, and that budget has
      to cover the largest model the search may choose.

    ``design_mode`` is forced to ``nominal`` **unless the instance-aware
    inputs are supplied**.  ``shared`` mode sums the fitted terms over every
    torsion instance carrying a quartet key, so it needs the
    ``TorsionInstance`` list (and the ``DihedralSpec``s that go with it) from
    Phase 2.5's topology code.  Pass ``instances=`` and ``specs=`` and the
    fitter stays in ``shared`` mode, fitting through
    ``fitting.build_fit_data``; omit them and the substitution to ``nominal``
    is recorded in ``FitResult.warnings`` rather than made quietly.

    **What ``shared`` mode costs, and why that is DESIGN 5.2.** A
    ``shared``-mode correction is a function of all the instance angles, and
    the non-driven ones only exist on a relaxed geometry.  So
    :meth:`evaluate` -- the analytic full-grid metric the
    :class:`ConvergenceMonitor` needs -- has no meaning in ``shared`` mode
    and **raises** instead of silently answering a different question;
    :attr:`supports_grid_evaluation` is ``False``.
    :meth:`correction_on_points` works in both modes, because a computed
    point carries every instance angle, which is what makes the held-out
    stop (:class:`HeldOutMonitor`) mode-agnostic.
    """

    def __init__(
        self,
        d: int,
        quartet_keys: Optional[Sequence[str]] = None,
        settings: Optional[FitSettings] = None,
        atom_types: Optional[Dict[str, Tuple[str, str, str, str]]] = None,
        instances: Optional[Sequence[Any]] = None,
        specs: Optional[Sequence[Any]] = None,
    ) -> None:
        from . import fitting as _fitting  # raises if the engine is absent

        self._fitting = _fitting
        self.d = int(d)
        base = settings or FitSettings()
        requested = base.design_mode
        self.instances: Optional[List[Any]] = (
            None if not instances else list(instances)
        )
        self.specs: Optional[List[Any]] = None if not specs else list(specs)
        self._design_note = ""
        if requested == "shared" and self.instances is None:
            base = replace(base, design_mode="nominal")
            self._design_note = (
                f"design_mode={requested!r} requires the "
                "TorsionInstance list; the driver fitted in 'nominal' mode on the "
                "driven dihedrals only"
            )
        elif requested == "shared":
            if self.specs is None:
                raise ValueError(
                    "design_mode='shared' needs both instances= and specs=: the "
                    "instance list says which torsions share each parameter set, "
                    "and the DihedralSpecs say which of them are driven. Pass "
                    "specs= (e.g. topology.resolve_dihedral_specs(...)) or use "
                    "design_mode='nominal'."
                )
            if len(self.specs) != self.d:
                raise ValueError(
                    f"specs has {len(self.specs)} entries but the fitter is "
                    f"d={self.d}"
                )
        elif self.instances is not None:
            raise ValueError(
                f"instances= were given but design_mode={requested!r}; a nominal "
                "fit ignores the instance list, so passing it would silently do "
                "nothing. Use FitSettings(design_mode='shared')."
            )
        self.settings = base
        if quartet_keys is None:
            if self.specs is not None:
                quartet_keys = [s.quartet_key for s in self.specs]
            else:
                quartet_keys = [f"phi{i + 1}" for i in range(self.d)]
        if len(quartet_keys) != self.d:
            raise ValueError("quartet_keys must have one entry per driven dihedral")
        self.quartet_keys: List[str] = [str(k) for k in quartet_keys]
        self.unique_keys: List[str] = list(dict.fromkeys(self.quartet_keys))
        #: every parameter set the fit can produce.  In ``shared`` mode that
        #: is one per *instance* quartet key, which is strictly more than the
        #: driven keys and is what sets ``n_free_params`` (and hence ``n_min``).
        self.parameter_set_keys: List[str] = (
            list(dict.fromkeys(str(i.quartet_key) for i in self.instances))
            if self.instances is not None
            else list(self.unique_keys)
        )
        self.atom_types = dict(atom_types or {})
        self.periodicities: Tuple[int, ...] = tuple(
            int(n) for n in self.settings.periodicities
        )

    @property
    def design_mode(self) -> str:
        return str(self.settings.design_mode)

    @property
    def supports_grid_evaluation(self) -> bool:
        """``False`` in ``shared`` mode -- see DESIGN 5.2 and :meth:`evaluate`."""
        return self.settings.design_mode != "shared"

    @property
    def n_free_params(self) -> int:
        """Full-basis parameter count: ``1 + 2 * nmax * n_parameter_sets``.

        In ``shared`` mode the parameter sets are the **instance** quartet
        keys, not the driven ones, so this is the number the
        ``~1.25 x n_columns`` CV-selectability floor applies to (item 3:
        butane 31, butanol 71, ccssco 51 columns in ``shared`` mode against
        11 / 21 / 31 in ``nominal``).
        """
        n = 2 * len(self.periodicities) * len(self.parameter_set_keys)
        return n + (1 if self.settings.global_constant else 0)

    def angles_of(self, point: SamplePoint) -> Optional[np.ndarray]:
        """Angles used in the design matrix, per ``settings.angle_source``."""
        return angles_for_point(point, self.d, self.settings.angle_source)

    def fit(self, points: Sequence[SamplePoint]) -> FitResult:
        if self.settings.design_mode == "shared":
            return self._fit_shared(points)
        rows: List[np.ndarray] = []
        e_ref: List[float] = []
        e_mm: List[float] = []
        n_excluded = 0
        for p in points:
            if not p.ok or p.e_ref is None or p.e_mm is None:
                n_excluded += 1
                continue
            if not (math.isfinite(p.e_ref) and math.isfinite(p.e_mm)):
                n_excluded += 1
                continue
            ang = self.angles_of(p)
            if ang is None:
                n_excluded += 1
                continue
            rows.append(ang)
            e_ref.append(float(p.e_ref))
            e_mm.append(float(p.e_mm))
        if not rows:
            raise ValueError(
                "no usable points: every candidate was ok=False or had no usable "
                "E_ref / E_MM / angles"
            )
        result = self._fitting.fit_surface(
            np.asarray(rows, dtype=float).reshape(len(rows), self.d),
            e_ref,
            e_mm,
            keys=self.quartet_keys,
            atom_types=self.atom_types or None,
            settings=self.settings,
        )
        if self._design_note:
            result.warnings.append(self._design_note)
        if n_excluded:
            result.warnings.append(
                f"{n_excluded} point(s) excluded from the fit (ok=False or no usable "
                "E_ref - E_MM); they are in the store with their reason"
            )
        return result

    def _fit_shared(self, points: Sequence[SamplePoint]) -> FitResult:
        """The instance-aware fit, through ``fitting.build_fit_data``.

        ``build_fit_data`` is the entry point that cross-checks the instance
        keying against the data (positionally, and **geometrically** when the
        points carry geometry), counts every dropped point with its reason,
        and refuses ``angle_source='target'``.  None of that is reimplemented
        here.
        """
        data = self._fitting.build_fit_data(
            list(points), self.specs, self.instances, self.settings
        )
        return self._fitting.fit(data, self.settings, specs=self.specs)

    def evaluate(self, fit: FitResult, angles_deg: np.ndarray) -> np.ndarray:
        """The exported AMBER correction on ``(M, d)`` driven angles.

        Raises in ``shared`` mode.  That is DESIGN 5.2 stated in code: a
        ``shared`` correction sums over every torsion instance, and the
        non-driven instances' angles exist only on a relaxed geometry, so the
        correction has **no value** at an uncomputed grid node.  Returning
        the driven-only sum here would answer a different question while
        looking like an answer to this one.  Use
        :meth:`correction_on_points` on computed points instead -- that is
        what the held-out stop does.
        """
        if self.settings.design_mode == "shared":
            raise ValueError(
                "a shared-mode fit cannot be evaluated on an analytic grid: its "
                "columns sum over every torsion instance, and the non-driven "
                "instances' angles only exist on a relaxed geometry, so there is "
                "no value at an uncomputed node (DESIGN 5.2). Use "
                "correction_on_points() on computed points, or fit in 'nominal' "
                "mode if an analytic grid metric is what you need."
            )
        angles = np.atleast_2d(np.asarray(angles_deg, dtype=float))
        if angles.shape[1] != self.d:
            raise ValueError(
                f"angles have {angles.shape[1]} columns but the fitter is d={self.d}"
            )
        blocks: Dict[str, np.ndarray] = {}
        for key in self.unique_keys:
            members = [i for i, k in enumerate(self.quartet_keys) if k == key]
            blocks[key] = angles[:, members]
        present = {k: v for k, v in blocks.items() if k in fit.parameter_sets}
        if not present:
            return np.zeros(angles.shape[0], dtype=float)
        return np.asarray(
            self._fitting.amber_correction(fit.parameter_sets, present), dtype=float
        )

    def correction_on_points(
        self, fit: FitResult, points: Sequence[SamplePoint]
    ) -> np.ndarray:
        """The exported AMBER correction at each computed point.

        Works in **both** design modes, because a computed point carries the
        measured angle of every torsion instance -- the thing an analytic
        grid node does not have.  In ``nominal`` mode the blocks are the
        ``d`` driven angles; in ``shared`` mode they are every instance angle
        of every parameter set, summed, exactly as ``amber_correction``
        summing over a frcmod's torsions would be.

        In ``shared`` mode the instance angles are taken from the point's
        **geometry** when it carries one, by re-measuring each instance from
        its own ``(i,j,k,l)``, and from the position-keyed
        ``SamplePoint.angles_instances`` otherwise.  Positional keying is the
        silent-failure class item 6 measured at up to 134 kcal/mol, so the
        fallback warns once rather than passing quietly.
        """
        pts = list(points)
        if not pts:
            return np.zeros(0, dtype=float)
        if self.settings.design_mode == "shared":
            blocks = self._instance_blocks(pts)
        else:
            rows = []
            for p in pts:
                ang = self.angles_of(p)
                if ang is None:
                    raise ValueError(
                        f"point {p.point_id} has no usable angles for "
                        f"angle_source={self.settings.angle_source!r}"
                    )
                rows.append(np.asarray(ang, dtype=float))
            angles = np.asarray(rows, dtype=float).reshape(len(rows), self.d)
            blocks = {}
            for key in self.unique_keys:
                members = [i for i, k in enumerate(self.quartet_keys) if k == key]
                blocks[key] = angles[:, members]
        present = {k: v for k, v in blocks.items() if k in fit.parameter_sets}
        if not present:
            return np.zeros(len(pts), dtype=float)
        return np.asarray(
            self._fitting.amber_correction(fit.parameter_sets, present), dtype=float
        )

    def _instance_blocks(
        self, points: Sequence[SamplePoint]
    ) -> Dict[str, np.ndarray]:
        """``{quartet_key: (n_points, n_instances_of_that_key)}`` angles."""
        from .topology import measure_dihedrals

        assert self.instances is not None  # guaranteed by shared mode
        quartets = [
            tuple(int(i) for i in ins.indices) for ins in self.instances
        ]
        side = "geom_mm" if self.settings.angle_source == "mm" else "geom_ref"
        table = np.full((len(points), len(quartets)), np.nan, dtype=float)
        positional = 0
        for i, p in enumerate(points):
            geom = getattr(p, side, None)
            if geom is None and side == "geom_mm":
                geom = p.geom_ref
            if geom is not None:
                table[i] = measure_dihedrals(
                    np.asarray(geom, dtype=float), quartets
                )
                continue
            stored = p.angles_instances or {}
            if len(stored) != len(quartets):
                raise ValueError(
                    f"point {p.point_id} carries {len(stored)} instance angle(s) "
                    f"but the fitter has {len(quartets)} instance(s), and no "
                    "geometry to re-measure from; the position-keyed angles "
                    "cannot be trusted (item 6)"
                )
            positional += 1
            for j in range(len(quartets)):
                table[i, j] = float(stored[j])
        if positional:
            logger.warning(
                "%d of %d point(s) had no geometry, so their shared-mode "
                "instance angles were read POSITIONALLY from "
                "SamplePoint.angles_instances; a same-length but differently "
                "ordered instance list is undetectable that way (item 6 measured "
                "2.37 -> 134.83 kcal/mol with the training RMSE unchanged)",
                positional, len(points),
            )
        blocks: Dict[str, List[np.ndarray]] = {}
        for j, ins in enumerate(self.instances):
            blocks.setdefault(str(ins.quartet_key), []).append(table[:, j])
        return {k: np.column_stack(v) for k, v in blocks.items()}


def make_fitter(
    d: int,
    quartet_keys: Optional[Sequence[str]] = None,
    settings: Optional[FitSettings] = None,
    prefer: str = "auto",
    instances: Optional[Sequence[Any]] = None,
    specs: Optional[Sequence[Any]] = None,
) -> Fitter:
    """Return the production fitter when available, else the minimal stub.

    ``prefer`` is ``"auto"`` (default), ``"production"`` or ``"minimal"``.
    With ``"auto"`` the real engine is used whenever ``fitting.py`` imports,
    and falling back to the stub is **logged as a warning** so a run can
    never quietly end up on the placeholder.

    ``instances`` / ``specs`` turn on the instance-aware ``shared`` mode (see
    :class:`ProductionFitter`).  They are refused by ``prefer="minimal"``
    rather than silently ignored: the minimal fitter has no ``shared`` mode.
    """
    if prefer not in ("auto", "production", "minimal"):
        raise ValueError(f"prefer must be auto|production|minimal, got {prefer!r}")
    if prefer == "minimal":
        if instances:
            raise ValueError(
                "MinimalLLSFitter has no shared/instance-aware mode; use "
                "prefer='production'"
            )
        return MinimalLLSFitter(d, quartet_keys, settings)
    try:
        return ProductionFitter(
            d, quartet_keys, settings, instances=instances, specs=specs
        )
    except Exception as exc:  # noqa: BLE001
        if prefer == "production" or instances:
            # falling back with an instance list would silently downgrade a
            # shared-mode request to nominal, which is the DESIGN 5.2 gap
            raise
        logger.warning(
            "parametrizani2.fitting is unavailable (%s); falling back to "
            "MinimalLLSFitter, which does no term selection and is NOT the "
            "production engine", exc,
        )
        return MinimalLLSFitter(d, quartet_keys, settings)


class MinimalLLSFitter:
    """A small, honest linear least-squares fit of the torsion correction.

    Model (DESIGN section 3.1, the cos/sin form with one global constant)::

        E_ref - E_MM  ~  c0 + sum_q sum_n [ a_qn cos(n phi_q) + b_qn sin(n phi_q) ]

    exported as ``pk = hypot(a, b) >= 0``, ``phase = atan2(b, a)``.

    Scope, deliberately
    -------------------
    * honours ``FitSettings.periodicities``, ``global_constant``,
      ``angle_source``, ``energy_cap``, ``weight_mode``, ``kT``,
      ``n_folds``, ``random_state`` and ``dedup_tol_deg``;
    * ties two driven dihedrals that share a ``quartet_key`` into one
      parameter set (DESIGN section 3.5);
    * **does not** implement the ``shared`` instance-sum design matrix,
      ``phase_mode="symmetric"``, nested term-set model selection or the
      ``v1`` compatibility basis.  Those belong to ``fitting.py`` (Agent B)
      and this class will be replaced by it.

    Anything unsupported that is requested is recorded in
    ``FitResult.warnings`` rather than ignored.
    """

    def __init__(
        self,
        d: int,
        quartet_keys: Optional[Sequence[str]] = None,
        settings: Optional[FitSettings] = None,
        rcond: float = 1e-10,
    ) -> None:
        self.d = int(d)
        self.settings = settings or FitSettings()
        if quartet_keys is None:
            quartet_keys = [f"phi{i + 1}" for i in range(self.d)]
        if len(quartet_keys) != self.d:
            raise ValueError("quartet_keys must have one entry per driven dihedral")
        self.quartet_keys: List[str] = [str(k) for k in quartet_keys]
        # unique keys, first-appearance order (stable column layout)
        self.unique_keys: List[str] = list(dict.fromkeys(self.quartet_keys))
        self.periodicities: Tuple[int, ...] = tuple(
            int(n) for n in self.settings.periodicities
        )
        self.rcond = float(rcond)

    # ------------------------------------------------------------ geometry

    @property
    def n_free_params(self) -> int:
        """``1 + 2 * nmax * n_parameter_sets`` with the default settings."""
        n = 2 * len(self.periodicities) * len(self.unique_keys)
        return n + (1 if self.settings.global_constant else 0)

    @property
    def supports_grid_evaluation(self) -> bool:
        """Always True: this fitter has no ``shared`` mode to begin with."""
        return True

    def angles_of(self, point: SamplePoint) -> Optional[np.ndarray]:
        """Angles used in the design matrix, per ``settings.angle_source``.

        See :func:`angles_for_point` for the ``mm -> ref -> target`` chain.
        """
        return angles_for_point(point, self.d, self.settings.angle_source)

    def correction_on_points(
        self, fit: FitResult, points: Sequence[SamplePoint]
    ) -> np.ndarray:
        """The exported correction at each point's own measured angles."""
        pts = list(points)
        if not pts:
            return np.zeros(0, dtype=float)
        rows = []
        for p in pts:
            ang = self.angles_of(p)
            if ang is None:
                raise ValueError(
                    f"point {p.point_id} has no usable angles for "
                    f"angle_source={self.settings.angle_source!r}"
                )
            rows.append(np.asarray(ang, dtype=float))
        return self.evaluate(
            fit, np.asarray(rows, dtype=float).reshape(len(rows), self.d)
        )

    def design_matrix(self, angles: np.ndarray) -> np.ndarray:
        """Columns: ``[1]`` then ``cos/sin(n * phi_q)`` per set and periodicity."""
        angles = np.atleast_2d(np.asarray(angles, dtype=float))
        cols: List[np.ndarray] = []
        if self.settings.global_constant:
            cols.append(np.ones(angles.shape[0]))
        rad = np.radians(angles)
        for key in self.unique_keys:
            members = [i for i, k in enumerate(self.quartet_keys) if k == key]
            for n in self.periodicities:
                cols.append(np.sum(np.cos(n * rad[:, members]), axis=1))
                cols.append(np.sum(np.sin(n * rad[:, members]), axis=1))
        return np.stack(cols, axis=1)

    # ----------------------------------------------------------------- fit

    def _prepare(self, points: Sequence[SamplePoint]):
        warnings: List[str] = []
        if self.settings.design_mode != "nominal":
            warnings.append(
                "MinimalLLSFitter uses the per-driven-dihedral design matrix; "
                f"design_mode={self.settings.design_mode!r} (instance sums) is "
                "Agent B's fitting.py"
            )
        if self.settings.phase_mode != "asymmetric":
            warnings.append(
                f"phase_mode={self.settings.phase_mode!r} not implemented here; "
                "free phase (cos+sin) used"
            )
        if self.settings.basis not in ("gaff", "hopkins"):
            warnings.append(
                f"basis={self.settings.basis!r} not implemented here; "
                "the explicit periodicities were used"
            )

        rows: List[np.ndarray] = []
        ys: List[float] = []
        used: List[SamplePoint] = []
        n_excluded_not_ok = 0
        n_excluded_angles = 0
        n_excluded_dup = 0
        # de-duplication by rounded key rather than an O(n^2) metric scan:
        # all angles are already wrapped canonically, so bucketing at the
        # tolerance is equivalent except exactly on a bucket boundary, and it
        # keeps a 5,832-point full-grid fit instantaneous.
        decimals = max(0, int(round(-math.log10(max(self.settings.dedup_tol_deg, 1e-12)))))
        seen: set = set()
        for p in points:
            if not p.ok:
                n_excluded_not_ok += 1
                continue
            delta = p.delta
            if delta is None or not math.isfinite(delta):
                n_excluded_not_ok += 1
                continue
            ang = self.angles_of(p)
            if ang is None:
                n_excluded_angles += 1
                continue
            key = tuple(np.round(ang, decimals))
            if key in seen:
                n_excluded_dup += 1
                continue
            seen.add(key)
            rows.append(ang)
            ys.append(float(delta))
            used.append(p)

        if n_excluded_angles:
            warnings.append(
                f"{n_excluded_angles} ok point(s) had no usable angles for "
                f"angle_source={self.settings.angle_source!r} and were excluded"
            )
        if n_excluded_dup:
            warnings.append(f"{n_excluded_dup} duplicate point(s) collapsed")

        angles = np.asarray(rows, dtype=float).reshape(len(rows), self.d)
        y = np.asarray(ys, dtype=float)

        # energy cap, relative to the minimum reference energy
        if self.settings.energy_cap is not None and used:
            e_ref = np.array([p.e_ref for p in used], dtype=float)
            keep = (e_ref - np.min(e_ref)) <= float(self.settings.energy_cap)
            if not np.all(keep):
                warnings.append(
                    f"{int(np.sum(~keep))} point(s) dropped by energy_cap="
                    f"{self.settings.energy_cap} kcal/mol"
                )
            angles, y = angles[keep], y[keep]
            used = [p for p, k in zip(used, keep) if k]

        # weights
        if self.settings.weight_mode == "boltzmann" and used:
            e_ref = np.array([p.e_ref for p in used], dtype=float)
            w = np.exp(-(e_ref - np.min(e_ref)) / float(self.settings.kT))
        elif self.settings.weight_mode == "uniform":
            w = np.ones(len(used), dtype=float)
        else:
            warnings.append(
                f"weight_mode={self.settings.weight_mode!r} unknown; uniform used"
            )
            w = np.ones(len(used), dtype=float)
        return angles, y, w, used, warnings, n_excluded_not_ok

    @staticmethod
    def _solve(X: np.ndarray, y: np.ndarray, w: np.ndarray, rcond: float):
        """Column-scaled weighted least squares.  Returns coefficients + diagnostics."""
        sw = np.sqrt(w)[:, None]
        Xw = X * sw
        yw = y * np.sqrt(w)
        scale = np.linalg.norm(Xw, axis=0)
        scale[scale == 0.0] = 1.0
        coef_scaled, _res, rank, sv = np.linalg.lstsq(Xw / scale, yw, rcond=rcond)
        coef = coef_scaled / scale
        cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf")
        return coef, int(rank), cond

    def fit(self, points: Sequence[SamplePoint]) -> FitResult:
        """Fit ``E_ref - E_MM``.  Failed points are excluded, never fitted."""
        angles, y, w, used, warnings, n_not_ok = self._prepare(points)
        n_params = self.n_free_params
        if len(used) == 0:
            raise ValueError("no usable points: every candidate was ok=False or unusable")
        if len(used) < n_params:
            warnings.append(
                f"UNDERDETERMINED: {len(used)} usable point(s) < {n_params} free "
                "parameters; the fit is a minimum-norm solution and must not be trusted"
            )

        X = self.design_matrix(angles)
        coef, rank, cond = self._solve(X, y, w, self.rcond)
        pred = X @ coef
        resid = y - pred
        rmse_train = float(np.sqrt(np.mean(resid ** 2)))

        rank_deficient = rank < X.shape[1]
        if rank_deficient:
            warnings.append(
                f"RANK DEFICIENT: rank {rank} < {X.shape[1]} columns "
                f"(cond = {cond:.3e}); some terms are not determined by the data"
            )

        # unpack into parameter sets
        offset = 1 if self.settings.global_constant else 0
        c0 = float(coef[0]) if self.settings.global_constant else 0.0
        parameter_sets: Dict[str, ParameterSet] = {}
        j = offset
        for key in self.unique_keys:
            cos_c: Dict[int, float] = {}
            sin_c: Dict[int, float] = {}
            terms: List[FitTerm] = []
            for n in self.periodicities:
                a = float(coef[j])
                b = float(coef[j + 1])
                j += 2
                cos_c[int(n)] = a
                sin_c[int(n)] = b
                pk = float(math.hypot(a, b))
                phase = float(math.degrees(math.atan2(b, a)) % 360.0)
                terms.append(FitTerm(periodicity=int(n), pk=pk, phase=phase, idivf=1))
            parameter_sets[key] = ParameterSet(
                quartet_key=key, atom_types=None, terms=terms,
                cos_coeffs=cos_c, sin_coeffs=sin_c,
            )

        rmse_cv = self.cv_rmse(angles, y, w)
        result = FitResult(
            parameter_sets=parameter_sets,
            constant=c0,
            rmse_train=rmse_train,
            rmse_cv=rmse_cv,
            n_points=len(used),
            n_params=n_params,
            rank=rank,
            condition_number=cond,
            rank_deficient=bool(rank_deficient),
            warnings=warnings,
            term_sets={k: list(self.periodicities) for k in self.unique_keys},
            residuals=resid,
            settings=self.settings,
        )
        if n_not_ok:
            result.warnings.append(
                f"{n_not_ok} point(s) excluded from the fit (ok=False or no usable "
                "E_ref - E_MM); they are in the store with their reason"
            )
        return result

    def cv_rmse(self, angles: np.ndarray, y: np.ndarray, w: np.ndarray) -> Optional[float]:
        """k-fold CV RMSE (``settings.n_folds``, shuffled with a fixed seed).

        Returns ``None`` -- never a fabricated number -- when there are too
        few points for every fold's training set to exceed the parameter
        count.
        """
        n = len(y)
        k = int(self.settings.n_folds)
        if k < 2 or n < k:
            return None
        n_train_min = n - int(math.ceil(n / k))
        if n_train_min <= self.n_free_params:
            return None
        rng = np.random.default_rng(int(self.settings.random_state))
        order = rng.permutation(n)
        folds = np.array_split(order, k)
        errs: List[np.ndarray] = []
        for f in folds:
            mask = np.ones(n, dtype=bool)
            mask[f] = False
            Xtr = self.design_matrix(angles[mask])
            coef, _rank, _cond = self._solve(Xtr, y[mask], w[mask], self.rcond)
            Xte = self.design_matrix(angles[~mask])
            errs.append(y[~mask] - Xte @ coef)
        allerr = np.concatenate(errs)
        return float(np.sqrt(np.mean(allerr ** 2)))

    def evaluate(self, fit: FitResult, angles_deg: np.ndarray) -> np.ndarray:
        """The fitted correction on ``(M, d)`` driven angles (no constant)."""
        return evaluate_correction_on_angles(fit, self.quartet_keys, angles_deg)


# ==========================================================================
# convergence
# ==========================================================================


@dataclass
class ConvergenceSettings:
    """Each criterion is separately configurable and separately inspectable.

    Attributes
    ----------
    tol_kcal
        Convergence tolerance on the **maximum change of the fitted torsion
        correction evaluated analytically on the full grid**, in kcal/mol.
        Default 0.05, i.e. half of the thesis's 0.1 kcal/mol "same as the
        full scan" criterion, so the stopping rule is stricter than the
        accuracy claim it supports.
    window
        ``k``: how many consecutive refits must all show a change below
        ``tol_kcal``.  Default 5 (DESIGN section 5).
    grid_step_deg
        Step of the grid the correction is compared on.  Default **5 deg**,
        deliberately much finer than the *sampling* step and independent of
        it.  The metric is a maximum over grid nodes, so a coarse metric grid
        is blind to exactly the high-periodicity components that are still
        moving: on a 15 deg grid a pure ``cos(6*phi - delta)`` is sampled
        only four times per period and its maximum is underestimated by up to
        ~20% (measured: 0.799 instead of 1.0), whereas 5 deg gives 0.993.
        The grid is *analytic* -- no chemistry, just the Fourier series -- so
        the cost is small: 373,248 nodes at ``d = 3``, 73 ms per refit.
        The step is checked against ``basis_periodicities`` for aliasing
        (:func:`parametrizani2.sampling.alias_report`), because a metric grid
        that aliases the basis cannot see the aliased terms change at all.
    basis_periodicities
        The periodicities the fit uses, for that alias check.  Default is the
        ``gaff`` basis.
    grid_max_nodes
        If the full grid would exceed this, a fixed, seeded random subset of
        this size is used instead and the fact is recorded in
        ``ConvergenceState.notes``.  Default 500,000, which lets the full
        5 deg grid through up to ``d = 3``.
    cv_tol_kcal
        The CV RMSE counts as "stopped improving" when the best CV RMSE
        inside the window is no better than the best before the window by
        more than this.  Default 0.01 kcal/mol.
    cv_window
        Window for the CV criterion; defaults to ``window``.
    require_cv
        If True (default) convergence needs **both** criteria, as DESIGN
        section 5 requires.  When the fitter returns no CV RMSE at all the
        criterion is reported as ``None`` and a note is recorded; it then
        cannot block convergence (and that is said out loud) because there is
        nothing to test.
    """

    tol_kcal: float = 0.05
    window: int = 5
    grid_step_deg: float = 5.0
    basis_periodicities: Tuple[int, ...] = (1, 2, 3, 4, 6)
    grid_max_nodes: int = 500_000
    cv_tol_kcal: float = 0.01
    cv_window: Optional[int] = None
    require_cv: bool = True
    on_alias: str = "warn"
    seed: int = 0
    #: how the window of correction changes is reduced to one number.
    #: ``"max"`` is the **specified** criterion (every one of the last
    #: ``window`` changes must be below ``tol_kcal``) and is the default.
    #: ``"median"`` and ``"mean"`` are strictly looser and exist because the
    #: max-of-k rule turns out not to fire on real data within the hard cap
    #: (see reports/sampling_and_ground_truth.md): the change series is noisy
    #: rather than monotone, and discrete term-set switches inject jumps that
    #: do not decay.  Anything other than ``"max"`` is a documented deviation
    #: from the specification and is recorded in ``ConvergenceState.notes``.
    corr_statistic: str = "max"
    #: Restart the window whenever the fitted **term set** changes.
    #:
    #: The window asks "have the parameters of *this* model stopped moving?".
    #: A greedy term-set switch is a *different model*, so a drift measured
    #: across it is not parameter drift at all.  Resetting makes the rule mean
    #: what it says: ``window`` consecutive refits, **at a fixed model**, all
    #: below ``tol_kcal``.
    #:
    #: **This is a correctness fix, not a performance fix.** Resetting is
    #: stricter than or equal to not resetting -- it can only ever delay
    #: convergence, never trigger it earlier -- and measured on the butanol
    #: ground truth it changes nothing at all: identical certification points
    #: (median N = 234) and identical term-switch counts, because a max-over-
    #: the-window rule already blocks for ``window`` refits after any jump.
    #: It is kept because the semantics are right and it costs nothing.
    #:
    #: What *does* move the certification point is **model churn**, controlled
    #: by ``FitSettings.cv_tol``, not by anything in this class.  See
    #: DESIGN.md section 5.1.
    #:
    #: Default True.  ``False`` reproduces the criterion exactly as originally
    #: specified; Phase 3 reports both.
    reset_window_on_term_switch: bool = True

    def __post_init__(self) -> None:
        if self.corr_statistic not in ("max", "median", "mean"):
            raise ValueError(
                f"corr_statistic must be max|median|mean, got {self.corr_statistic!r}"
            )


@dataclass
class ConvergenceState:
    """A full, inspectable snapshot of every criterion after one refit."""

    n_fits: int = 0
    n_points: int = 0
    # criterion 1: change of the analytic correction on the full grid
    corr_change: Optional[float] = None          # this refit vs the previous one
    corr_change_window: Optional[float] = None   # the statistic over the last k
    corr_change_max_window: Optional[float] = None
    corr_change_median_window: Optional[float] = None
    corr_change_mean_window: Optional[float] = None
    corr_statistic: str = "max"
    #: True when the fitted term set differs from the previous refit, so the
    #: measured change is a *model switch* rather than parameters drifting
    term_set_changed: Optional[bool] = None
    #: True when the term set changed and the window was restarted because of
    #: it (see ``ConvergenceSettings.reset_window_on_term_switch``).
    window_reset: bool = False
    corr_ok: Optional[bool] = None
    # criterion 2: CV RMSE plateau
    cv_rmse: Optional[float] = None
    cv_best_in_window: Optional[float] = None
    cv_best_before_window: Optional[float] = None
    cv_improvement: Optional[float] = None
    cv_ok: Optional[bool] = None
    # overall
    converged: bool = False
    notes: List[str] = field(default_factory=list)

    def describe(self) -> str:
        def fmt(x):
            return "n/a" if x is None else f"{x:.4f}"

        switched = "" if not self.term_set_changed else " TERMS-SWITCHED"
        return (
            f"fits={self.n_fits} N={self.n_points} | "
            f"corr: last={fmt(self.corr_change)} "
            f"{self.corr_statistic}_window={fmt(self.corr_change_window)} "
            f"(max={fmt(self.corr_change_max_window)} "
            f"med={fmt(self.corr_change_median_window)}) "
            f"ok={self.corr_ok}{switched} | "
            f"cv: rmse={fmt(self.cv_rmse)} improvement={fmt(self.cv_improvement)} "
            f"ok={self.cv_ok} | converged={self.converged}"
        )


class ConvergenceMonitor:
    """Track the fitted correction and the CV RMSE across refits.

    Criterion 1 (correction change).  After each refit the fitted correction
    is evaluated analytically on the full ``grid_step_deg`` grid and
    **mean-centred** (the AMBER ``pk*(1+cos)`` form carries an arbitrary
    constant ``sum pk``, and only the *shape* of the correction is physics --
    see DESIGN section 3.3).  ``corr_change`` is
    ``max_grid |E_corr(fit_i) - E_corr(fit_{i-1})|``.  The criterion is met
    when the last ``window`` consecutive changes are all below ``tol_kcal``.

    Criterion 2 (CV RMSE plateau).  ``cv_improvement`` is
    ``min(cv before the window) - min(cv inside the window)``; the criterion
    is met when that is ``<= cv_tol_kcal``, i.e. the last ``cv_window``
    refits bought no cross-validated accuracy.
    """

    def __init__(
        self, d: int, settings: Optional[ConvergenceSettings] = None
    ) -> None:
        self.d = int(d)
        self.settings = settings or ConvergenceSettings()
        self.grid, self.grid_note = self._build_grid()
        self.corr_history: List[np.ndarray] = []
        self.corr_changes: List[float] = []
        self.cv_history: List[Optional[float]] = []
        self.states: List[ConvergenceState] = []
        self.term_sets: List[Dict[str, Tuple[int, ...]]] = []

    def _build_grid(self) -> Tuple[np.ndarray, Optional[str]]:
        # a metric grid that aliases the basis cannot see the aliased terms
        # move, so the convergence test would declare victory over a
        # component it is structurally blind to
        check_identifiable(
            self.settings.grid_step_deg,
            self.settings.basis_periodicities,
            on_alias=self.settings.on_alias,
            context="convergence metric grid",
        )
        per_dim = int(round(360.0 / float(self.settings.grid_step_deg)))
        n_nodes = per_dim ** self.d
        if n_nodes <= self.settings.grid_max_nodes:
            return full_grid(self.d, self.settings.grid_step_deg), None
        rng = np.random.default_rng(self.settings.seed)
        m = int(self.settings.grid_max_nodes)
        if n_nodes > np.iinfo(np.int64).max:
            raise ValueError(
                f"convergence metric grid has {n_nodes} nodes at d={self.d} with "
                f"step {s.grid_step_deg} deg, which exceeds int64; this almost "
                "always means ConvergenceMonitor was constructed with something "
                "other than the dihedral dimension as its first argument"
            )
        idx = rng.choice(n_nodes, size=m, replace=False)
        sub = np.array(np.unravel_index(idx, (per_dim,) * self.d)).T
        grid = -180.0 + float(self.settings.grid_step_deg) * sub
        note = (
            f"convergence grid subsampled: {m} of {n_nodes} nodes "
            f"({self.settings.grid_step_deg} deg, d={self.d}, seed="
            f"{self.settings.seed})"
        )
        return grid.astype(float), note

    @property
    def n_grid_nodes(self) -> int:
        return int(self.grid.shape[0])

    def update(self, fit: FitResult, fitter: Fitter, n_points: int) -> ConvergenceState:
        """Record one refit and return the full criterion snapshot."""
        s = self.settings
        corr = np.asarray(fitter.evaluate(fit, self.grid), dtype=float)
        corr = corr - float(np.mean(corr))      # remove the arbitrary offset
        state = ConvergenceState(
            n_fits=len(self.corr_history) + 1,
            n_points=int(n_points),
            corr_statistic=s.corr_statistic,
        )
        if self.grid_note:
            state.notes.append(self.grid_note)
        if s.corr_statistic != "max":
            state.notes.append(
                f"corr_statistic={s.corr_statistic!r} is LOOSER than the specified "
                "max-over-the-window criterion"
            )

        term_set = {
            key: tuple(sorted(t.periodicity for t in ps.terms))
            for key, ps in fit.parameter_sets.items()
        }
        if self.term_sets:
            state.term_set_changed = bool(term_set != self.term_sets[-1])
        self.term_sets.append(term_set)

        if self.corr_history:
            change = float(np.max(np.abs(corr - self.corr_history[-1])))
            self.corr_changes.append(change)
            state.corr_change = change
            window = self.corr_changes[-s.window:]
            state.corr_change_max_window = float(np.max(window))
            state.corr_change_median_window = float(np.median(window))
            state.corr_change_mean_window = float(np.mean(window))
            state.corr_change_window = {
                "max": state.corr_change_max_window,
                "median": state.corr_change_median_window,
                "mean": state.corr_change_mean_window,
            }[s.corr_statistic]
            if len(self.corr_changes) >= s.window:
                state.corr_ok = bool(state.corr_change_window < s.tol_kcal)
            else:
                state.corr_ok = False
                state.notes.append(
                    f"only {len(self.corr_changes)} of {s.window} refit changes seen"
                )
            if state.term_set_changed:
                if s.reset_window_on_term_switch:
                    # Discard the window, including this change: it measures a
                    # model switch, not parameter drift.  The next `window`
                    # refits at a stable term set start the count afresh.
                    self.corr_changes.clear()
                    state.corr_ok = False
                    state.window_reset = True
                    state.corr_change_window = None
                    state.notes.append(
                        "the fitted term set changed at this refit, so the "
                        "convergence window was RESET (reset_window_on_term_switch"
                        "=True); parameter drift is only meaningful at a fixed model"
                    )
                elif state.corr_change >= s.tol_kcal:
                    state.notes.append(
                        "the fitted term set changed at this refit, so this change "
                        "is a model switch rather than parameters drifting"
                    )
        else:
            state.corr_ok = False
            state.notes.append("first fit: no change to compare yet")
        self.corr_history.append(corr)
        # only the previous surface is needed; a d=3 grid is 13,824 floats
        # per refit, so the history is capped rather than grown forever
        keep = max(2, int(s.window) + 1)
        if len(self.corr_history) > keep:
            del self.corr_history[:-keep]

        cv = fit.rmse_cv
        self.cv_history.append(None if cv is None else float(cv))
        state.cv_rmse = None if cv is None else float(cv)
        cvw = int(s.cv_window or s.window)
        known = [(i, v) for i, v in enumerate(self.cv_history) if v is not None]
        if not known:
            state.cv_ok = None
            state.notes.append(
                "fitter reported no CV RMSE; the CV plateau criterion cannot be "
                "evaluated and is NOT treated as a blocker"
            )
        elif len(known) < cvw + 1:
            state.cv_ok = False
            state.notes.append(
                f"only {len(known)} CV value(s), need {cvw + 1} for the plateau test"
            )
        else:
            vals = [v for _i, v in known]
            inside = vals[-cvw:]
            before = vals[:-cvw]
            state.cv_best_in_window = float(min(inside))
            state.cv_best_before_window = float(min(before))
            state.cv_improvement = float(
                state.cv_best_before_window - state.cv_best_in_window
            )
            state.cv_ok = bool(state.cv_improvement <= s.cv_tol_kcal)

        if s.require_cv:
            cv_blocks = state.cv_ok is False
        else:
            cv_blocks = False
        state.converged = bool(state.corr_ok) and not cv_blocks
        self.states.append(state)
        return state


# ==========================================================================
# the held-out stop
# ==========================================================================
#
# Why a second stopping rule exists at all.
#
# The rule DESIGN section 5 specifies -- "the max change of the fitted
# correction over the last k = 5 refits, evaluated analytically on a 5 deg
# grid, below 0.05 kcal/mol" -- has two measured problems.
#
# 1. It **never fires at d = 3**: 0 of 8 runs, at every ``cv_tol``, out to
#    360 points (``reports/data/stopping_ccssco.json``).  A rule that cannot
#    fire is not a stopping rule.
# 2. Its d = 2 behaviour is decided at the third decimal place.  On the
#    superseded single-start butanol grid it *missed* by 0.0003 kcal/mol; on
#    the rebuilt multi-start grid it fires.  Nothing about the method changed
#    between those two runs -- only the reference did.
#
# Both problems have the same cause: the metric watches the **model**, not
# the data.  It asks whether the fitted surface stopped moving, and a greedy
# term search makes the surface move discontinuously for as long as points
# keep arriving.
#
# A held-out set asks the question the user actually has: *does this fit
# predict energies at points it has never seen?*  It is a direct estimate of
# generalization error rather than of model churn, and -- the reason it
# matters for DESIGN 5.2 -- it is evaluated at **computed** points, which
# carry every torsion instance's measured angle.  So unlike the analytic-grid
# metric it can be evaluated in ``shared`` design mode, which is the mode
# that actually ships.


@dataclass
class HeldOutSettings:
    """Every knob of the held-out stop, with its justified default.

    Attributes
    ----------
    fraction
        Target fraction of **sampled** points reserved and never fitted.
        Default ``1/6`` (16.67%), inside the 15-20% band: large enough that
        the held-out RMSE is a usable statistic at the point counts this
        method targets, small enough that the reserve costs less than one
        refit's worth of accuracy.  It is realised as
        ``period = round(1/fraction)`` (see :class:`HeldOutSplit`), so the
        achieved fraction is exactly ``1/period``; the achieved value is
        recorded rather than assumed.
    assignment
        How a point is assigned to the reserve.

        ``"systematic"`` (default) holds out every ``period``-th point in
        **draw order**, with a seeded phase.  Exactly one point in every
        ``period`` consecutive draws is reserved, so the realised fraction is
        within ``1/N`` of the target at *every* N -- which matters, because
        this rule has to work at N = 30, not N = 3000.

        ``"hash"`` flips an independent seeded coin per point.  It is the
        textbook i.i.d. split and is kept for comparison, but at the point
        counts of interest its reserve size is binomial: at N = 30 and
        fraction 1/6 the held-out count has a standard deviation of 2.0,
        about +-40% of its mean, and a run can reach the window with one
        held-out point.  Measured in
        ``benchmarks/validation/heldout_stopping.py``.
    seed
        Phase of the systematic assignment / seed of the hash assignment.
        The split is a pure function of ``(seed, assignment, fraction)`` and
        of each point's ``point_id``, which the loop assigns in draw order,
        so it is reproducible and **independent of ``batch_size``** and of
        whether the run was resumed.
    tol_kcal
        The held-out RMSE counts as "stopped improving" when the best value
        inside the window is no better than the best before it by more than
        this.  Default **0.01 kcal/mol**, matching
        ``ConvergenceSettings.cv_tol_kcal`` and ``FitSettings.cv_tol``'s
        recommended value, and well below the accuracy the method claims.
    window
        ``k``: how many further refits must buy less than ``tol_kcal``.
        Default **8**.  DESIGN section 5 specifies ``k = 5`` for the
        correction-change rule and 5 was tried first; 8 is measurably better
        here and 12 is not better than 8.  On butanol ``shared``, 8 seeds:
        ``k = 5`` stops at N = 133 with a gap of +0.139 to the floor,
        ``k = 8`` at N = 142 with +0.096, ``k = 12`` at N = 154 with +0.117.
        At d = 3 the same ordering holds (+0.430 / +0.334 / +0.322).
    min_heldout
        The criterion is not allowed to fire with fewer than this many
        usable held-out points, however flat the curve looks.

        Refits whose reserve is smaller than this are **not entered into the
        plateau history at all**, only recorded with a note.  That is not
        tidiness: a held-out RMSE over 2-5 points is biased low by ~0.3
        kcal/mol with a standard deviation of 0.44 (measured, butanol), so a
        spuriously small early value becomes ``min(before the window)`` and
        the plateau test fires at the first N where it is allowed to.  That
        is what the first version of this rule did.
    max_heldout
        Freeze the reserve once it holds this many points; every later draw
        goes to training.  ``None`` lets it grow at ``fraction`` forever.

        **The default sets ``min_heldout == max_heldout == 30``**, so the
        criterion becomes eligible exactly when the reserve is complete and
        frozen, and every comparison inside the window is then scored on
        *identical* points.  Measured, 8 seeds, gap to the consistent floor
        at the stop (``nominal`` / ``shared``):

        =========  ==================  ==================
        reserve    butanol (d = 2)     ccssco (d = 3)
        =========  ==================  ==================
        20         N 142, +0.020/+0.096  N 174, +0.215/+0.334
        **30**     N 196, +0.021/+0.086  N 217, +0.104/+0.250
        40         N 256, +0.012/+0.086  N 286, +0.111/+0.239
        =========  ==================  ==================

        20 is enough at d = 2 and **not** at d = 3; 40 buys 0.01 for another
        40-70 points.  30 is the knee at d = 3 and costs 54 extra points at
        d = 2, and is shipped because a default that is adequate only at the
        lowest ``d`` tested is not a default.  A reserve scaling as
        ``10 * d`` reproduces both optima and is the obvious alternative, but
        it would be a line fitted to two values of ``d``, so it is recorded
        here rather than shipped.

        Note what 30 costs: the reserve is complete only at
        ``N = 30 / fraction = 180``, so **the rule cannot fire below N = 180**
        and is unusable on a grid smaller than that -- including the d = 1
        butane benchmark, whose whole grid is 36 nodes.  For a run that must
        be cheaper than 180 points, the fallback is
        ``ActiveLoopSettings.point_budget_factor``, not a smaller reserve.

        Supported with ``assignment="systematic"`` only, where the cap is a
        closed form in ``point_id`` and so still batch-size independent and
        resume-safe; ``"hash"`` would need to count all earlier points.

        A frozen reserve makes the plateau test **paired**: every refit is
        scored on exactly the same points, so a change in the score is a
        change in the *model* and nothing else.  With a growing reserve each
        refit is scored on a different (larger) set, which injects
        between-point scatter into the very quantity the rule is watching --
        measured on butanol ``nominal``, the held-out RMSE drifts from 0.29
        back up to 0.39 over N = 104 -> 236 while the full-grid RMSE sits
        still at 0.37-0.38.  Setting ``max_heldout`` costs the reserve's
        *share* of later points (it falls below ``fraction``) and buys a
        statistic whose movement means something.

        Supported with ``assignment="systematic"`` only, where the cap is a
        closed form in ``point_id`` and so still batch-size independent and
        resume-safe; ``"hash"`` would need to count all earlier points.
    offset
        Which points supply the arbitrary additive constant.  Relative
        energies only (DESIGN section 3.3), so a constant must be removed
        before any RMSE is taken, and *where it comes from* decides whether
        the score is honestly out-of-sample.

        ``"train"`` (default) takes the constant from the **training**
        residuals, so not one number in the held-out score was estimated on
        held-out data.  ``"heldout"`` mean-centres on the held-out points
        themselves, which is what a full-grid RMSE does and is therefore
        directly comparable to the published floors, but it fits one free
        parameter on the reserve and is biased low by ``sqrt(1 - 1/h)``
        (6.5% at ``h = 8``).  Both are measured; ``"train"`` is the default
        because it is the conservative one.
    """

    fraction: float = 1.0 / 6.0
    assignment: str = "systematic"
    seed: int = 0
    tol_kcal: float = 0.01
    window: int = 8
    min_heldout: int = 30
    max_heldout: Optional[int] = 30
    offset: str = "train"

    def __post_init__(self) -> None:
        if not (0.0 < float(self.fraction) < 0.5):
            raise ValueError(
                f"fraction must be in (0, 0.5), got {self.fraction!r}; holding "
                "out more than half the points is not a reserve, it is the run"
            )
        if self.assignment not in ("systematic", "hash"):
            raise ValueError(
                f"assignment must be 'systematic' or 'hash', got "
                f"{self.assignment!r}"
            )
        if self.offset not in ("train", "heldout"):
            raise ValueError(
                f"offset must be 'train' or 'heldout', got {self.offset!r}"
            )
        if int(self.window) < 1:
            raise ValueError("window must be >= 1")
        if int(self.min_heldout) < 2:
            raise ValueError(
                "min_heldout must be >= 2: an RMSE over one point is not an "
                "estimate of anything"
            )
        if float(self.tol_kcal) < 0.0:
            raise ValueError("tol_kcal must be >= 0")
        if self.max_heldout is not None:
            if int(self.max_heldout) < int(self.min_heldout):
                raise ValueError(
                    f"max_heldout={self.max_heldout} is below "
                    f"min_heldout={self.min_heldout}, so the criterion could "
                    "never fire"
                )
            if self.assignment != "systematic":
                raise ValueError(
                    "max_heldout is only supported with "
                    "assignment='systematic', where the cap is a closed form "
                    "in point_id; with 'hash' it would need to count every "
                    "earlier point and would stop being a pure function of "
                    "the point's own id"
                )


class HeldOutSplit:
    """A reproducible train / held-out partition of the sampled points.

    The partition is a pure function of each point's ``point_id``, which
    :class:`ActiveLoop` assigns in **draw order**.  Nothing about the
    chemistry, the energies or the success of a point enters it, so a point
    cannot migrate between the two sets depending on how it turned out, and a
    resumed run reproduces the identical split with no extra state.

    Is the reserve a fair sample of the torus?
    ------------------------------------------
    This is the question that decides whether the stop means anything: a
    reserve drawn from one corner of the torus would plateau as soon as the
    fit was locally right there, and would certify nothing.

    The argument is inherited, not assumed.  ``grid-random`` draws without
    replacement from a **uniform random permutation of the grid nodes**
    (:class:`~parametrizani2.sampling.Sampler`), so the draw order is
    exchangeable with respect to position on the torus.  Taking every
    ``period``-th element of a uniform random permutation therefore yields a
    **uniform random subset of the grid nodes**, which is exactly a fair
    sample.  ``continuous-random`` gives the same by independence.

    .. warning::
        ``grid-random`` is **no longer the shipped default**: pre-audit item 8
        made ``sobol`` the default sampling mode on the evidence of five
        molecules.  The held-out stop is still opt-in
        (``ActiveLoopSettings.heldout`` defaults to ``None``), so there is no
        shipped clash today -- but if this rule is promoted to the default
        stopping rule, the default pair would be
        ``assignment="systematic"`` with ``mode="sobol"``, which is exactly
        the combination :meth:`note_for_mode` warns about.  Promote
        ``assignment="hash"`` with it.

    ``sobol`` does **not**: its order is low-discrepancy by construction, so
    a systematic subsequence of it is a systematic sample of a structured
    sequence, not a simple random sample.  In practice it is *better* spread
    than random, but the unbiasedness argument above does not apply, and
    :meth:`note_for_mode` returns a note saying so rather than leaving the
    caller to assume it does.

    The claim is also checked empirically rather than left as an argument:
    ``benchmarks/validation/heldout_stopping.py`` compares the held-out RMSE
    against the full-grid RMSE of the same fit across every run and reports
    the bias and the scatter of the estimator.
    """

    def __init__(self, settings: Optional[HeldOutSettings] = None) -> None:
        self.settings = settings or HeldOutSettings()
        s = self.settings
        self.period = max(2, int(round(1.0 / float(s.fraction))))
        #: the fraction actually realised by ``period``, which is what any
        #: report should quote
        self.realised_fraction = 1.0 / float(self.period)
        self._phase = int(
            np.random.default_rng(int(s.seed)).integers(self.period)
        )

    @property
    def phase(self) -> int:
        """Which residue class modulo :attr:`period` is held out."""
        return self._phase

    def note_for_mode(self, mode: str) -> Optional[str]:
        """The honest caveat, if any, for a given sampling mode."""
        if self.settings.assignment == "systematic" and mode == "sobol":
            return (
                "sampling mode 'sobol' has a low-discrepancy (not exchangeable) "
                "draw order, so a systematic held-out subsequence of it is NOT a "
                "simple random sample of the torus and the unbiasedness argument "
                "for the held-out RMSE does not apply; use assignment='hash' for "
                "an i.i.d. reserve under sobol"
            )
        return None

    def is_heldout(self, point_id: int) -> bool:
        """True when this point is in the reserve and must never be fitted."""
        pid = int(point_id)
        if self.settings.assignment == "systematic":
            off = pid - self._phase
            if off % self.period != 0 or off < 0:
                return False
            if self.settings.max_heldout is None:
                return True
            # closed form: this is the (off // period)-th reserved point
            return (off // self.period) < int(self.settings.max_heldout)
        # one independent, reproducible coin per point
        draw = float(
            np.random.default_rng([int(self.settings.seed), pid]).random()
        )
        return draw < float(self.settings.fraction)

    def partition(
        self, points: Sequence[SamplePoint]
    ) -> Tuple[List[SamplePoint], List[SamplePoint]]:
        """``(train, heldout)``, by ``point_id``.  Never returns a point twice."""
        train: List[SamplePoint] = []
        held: List[SamplePoint] = []
        for p in points:
            (held if self.is_heldout(p.point_id) else train).append(p)
        return train, held

    def state(self) -> Dict[str, Any]:
        return {
            "assignment": self.settings.assignment,
            "fraction_requested": float(self.settings.fraction),
            "fraction_realised": self.realised_fraction,
            "period": self.period,
            "phase": self._phase,
            "seed": int(self.settings.seed),
            "offset": self.settings.offset,
            "tol_kcal": float(self.settings.tol_kcal),
            "window": int(self.settings.window),
            "min_heldout": int(self.settings.min_heldout),
            "max_heldout": self.settings.max_heldout,
        }


@dataclass
class HeldOutState:
    """One snapshot of the held-out criterion, fully inspectable."""

    n_fits: int = 0
    n_train: int = 0
    n_heldout: int = 0
    n_points: int = 0
    #: how many refits are in the plateau history, i.e. had a reserve of at
    #: least ``min_heldout`` points.  ``n_fits`` counts every refit.
    n_eligible: int = 0
    rmse: Optional[float] = None
    best_in_window: Optional[float] = None
    best_before_window: Optional[float] = None
    improvement: Optional[float] = None
    ok: Optional[bool] = None
    converged: bool = False
    notes: List[str] = field(default_factory=list)

    def describe(self) -> str:
        def fmt(x):
            return "n/a" if x is None else f"{x:.4f}"

        return (
            f"heldout: fits={self.n_fits} N={self.n_points} "
            f"(train={self.n_train} held={self.n_heldout}) "
            f"rmse={fmt(self.rmse)} improvement={fmt(self.improvement)} "
            f"ok={self.ok} converged={self.converged}"
        )


class HeldOutMonitor:
    """Stop when points the fit has never seen stop getting better.

    The criterion has the same shape as the CV plateau of
    :class:`ConvergenceMonitor` -- ``min(before the window) - min(inside the
    window) <= tol_kcal`` -- so it reads "the best held-out RMSE has not
    improved by more than ``tol_kcal`` over the last ``window`` refits".
    Using the running minimum rather than the last value makes the rule
    insensitive to a single noisy refit, and makes it impossible to certify a
    run that is still improving and merely stuttered.

    The monitor stores only numbers; **who computes the held-out RMSE, and in
    which design mode, is the caller's business** (see :func:`heldout_rmse`).
    That is deliberate: it is what lets the same rule monitor a
    ``shared``-mode fit, which the analytic-grid metric cannot do at all
    (DESIGN 5.2).
    """

    def __init__(self, settings: Optional[HeldOutSettings] = None) -> None:
        self.settings = settings or HeldOutSettings()
        #: every held-out RMSE ever seen, for diagnostics and plots
        self.all_rmse: List[Optional[float]] = []
        #: only the values the plateau test is allowed to use -- those whose
        #: reserve was at least ``min_heldout`` points.  See the note on
        #: ``HeldOutSettings.min_heldout`` for what including the rest cost.
        self.history: List[float] = []
        self.states: List[HeldOutState] = []

    def update(
        self, rmse: Optional[float], n_train: int, n_heldout: int
    ) -> HeldOutState:
        """Record one refit's held-out RMSE and return the criterion snapshot."""
        s = self.settings
        val = None
        if rmse is not None and math.isfinite(float(rmse)):
            val = float(rmse)
        self.all_rmse.append(val)
        state = HeldOutState(
            n_fits=len(self.all_rmse),
            n_train=int(n_train),
            n_heldout=int(n_heldout),
            n_points=int(n_train) + int(n_heldout),
            rmse=val,
        )
        eligible = val is not None and int(n_heldout) >= int(s.min_heldout)
        if eligible:
            self.history.append(float(val))
        state.n_eligible = len(self.history)

        if val is None:
            state.ok = False
            state.notes.append(
                "no usable held-out RMSE at this refit (no finite held-out "
                "point, or the fit could not be evaluated on them); the "
                "criterion cannot fire"
            )
        elif not eligible:
            state.ok = False
            state.notes.append(
                f"only {int(n_heldout)} held-out point(s), need "
                f"{int(s.min_heldout)} (min_heldout); this refit's held-out "
                "RMSE is recorded for diagnostics but kept OUT of the plateau "
                "history, because a score over a reserve that small is biased "
                "low and would become a spurious min(before the window)"
            )
        elif len(self.history) < int(s.window) + 1:
            state.ok = False
            state.notes.append(
                f"only {len(self.history)} eligible held-out RMSE value(s), "
                f"need {int(s.window) + 1} for the plateau test"
            )
        else:
            inside = self.history[-int(s.window):]
            before = self.history[: -int(s.window)]
            state.best_in_window = float(min(inside))
            state.best_before_window = float(min(before))
            state.improvement = float(
                state.best_before_window - state.best_in_window
            )
            state.ok = bool(state.improvement <= float(s.tol_kcal))
            if s.max_heldout is None:
                state.notes.append(
                    "the reserve is still growing (max_heldout=None), so "
                    "consecutive held-out RMSEs are scored on different point "
                    "sets and the plateau test is NOT paired"
                )
        state.converged = bool(state.ok)
        self.states.append(state)
        return state


class HeldOutLeak(AssertionError):
    """Raised when a reserved point could have reached the fit.

    An ``AssertionError`` on purpose: a leak makes the held-out RMSE an
    in-sample number, so the stopping rule would be certifying itself.  There
    is no degraded mode worth continuing into.
    """


def assert_no_leak(
    fit: FitResult,
    train_points: Sequence[SamplePoint],
    heldout_points: Sequence[SamplePoint],
) -> None:
    """Check that the reserve did not reach the fit.  Called on every refit.

    Two independent checks, because each catches what the other cannot.

    1. **Disjointness by ``point_id``.** The partition is a function of
       ``point_id``, so an overlap means two points share an id -- which
       would also corrupt the store.
    2. **Counting.** ``FitResult.n_points`` is how many rows the engine
       actually solved.  If it exceeds the number of *usable* training
       points, something put extra rows in, whatever the ids say.

    The strongest check of all is not expressible here and lives in the
    tests: replace every held-out energy with garbage and assert the fitted
    parameters are bit-identical (``tests/test_driver_heldout.py``).
    """
    train_ids = [int(p.point_id) for p in train_points]
    held_ids = {int(p.point_id) for p in heldout_points}
    overlap = held_ids.intersection(train_ids)
    if overlap:
        raise HeldOutLeak(
            f"{len(overlap)} held-out point id(s) are also in the training set "
            f"({sorted(overlap)[:8]}): the held-out RMSE would be an in-sample "
            "number and the stopping rule would be certifying itself"
        )
    if len(set(train_ids)) != len(train_ids):
        raise HeldOutLeak(
            "the training set contains duplicate point_id(s), so the held-out "
            "partition (which is keyed by point_id) cannot be trusted"
        )
    n_usable_train = len(_usable_for_scoring(train_points))
    if int(fit.n_points) > n_usable_train:
        raise HeldOutLeak(
            f"the fit solved {int(fit.n_points)} row(s) but only "
            f"{n_usable_train} usable training point(s) were handed to it; "
            "points from outside the training set reached the design matrix"
        )


#: The calibrated fallback budget, in units of ``fitter.n_free_params``.
#:
#: Measured in ``benchmarks/validation/heldout_stopping.py`` on the rebuilt
#: grids.  **It is a compromise, not a constant of nature**, and the reason
#: is structural: the number of points a surface needs is set by the volume
#: of the torus (``d``), while ``n_free_params`` is set by the molecule's
#: torsion inventory and is not monotone in ``d``.  See
#: ``ActiveLoopSettings.point_budget_factor`` for the measured spread, which
#: runs from 0.8 to 9.3 depending on ``d`` and design mode.
#:
#: 4.0 was chosen because it clears item 3's ``1.25 x`` CV-selectability
#: floor by 3.2x and lands within ~10% of where the held-out rule stops at
#: d = 3 in the shipped ``shared`` mode; it over-samples d <= 2.  It is
#: **not** the ``ActiveLoopSettings`` default: switching the loop's stopping
#: behaviour by default, during a pre-audit, would change every run's point
#: count for reasons unrelated to the audit.  Pass it explicitly.
RECOMMENDED_POINT_BUDGET_FACTOR = 4.0


def _usable_for_scoring(points: Sequence[SamplePoint]) -> List[SamplePoint]:
    """Points with both energies finite -- the only ones that can be scored."""
    out = []
    for p in points:
        if not p.ok or p.e_ref is None or p.e_mm is None:
            continue
        if not (math.isfinite(float(p.e_ref)) and math.isfinite(float(p.e_mm))):
            continue
        out.append(p)
    return out


def heldout_rmse(
    fit: FitResult,
    fitter: "Fitter",
    train_points: Sequence[SamplePoint],
    heldout_points: Sequence[SamplePoint],
    offset: str = "train",
) -> Optional[float]:
    """RMSE of ``E_MM + exported correction`` against ``E_ref`` on the reserve.

    The correction is the **exported** AMBER one (the terms that would be
    written to a frcmod), evaluated at the held-out points' own measured
    angles -- in ``nominal`` mode on the driven dihedrals, in ``shared`` mode
    summed over every torsion instance.  Both are possible here *because the
    held-out points were computed*: every instance angle was measured on the
    relaxed geometry and stored with the point.  That is precisely what an
    uncomputed analytic grid node does not have, and is why this rule works
    in the design mode that ships (DESIGN 5.2).

    ``offset="train"`` removes the arbitrary additive constant using the
    **training** residuals, so nothing in the returned number was estimated
    on held-out data.  ``offset="heldout"`` mean-centres on the reserve
    instead, which is comparable with a mean-centred full-grid RMSE but fits
    one free parameter on the reserve.

    Returns ``None`` when there is nothing to score.
    """
    held = _usable_for_scoring(heldout_points)
    if not held:
        return None
    try:
        corr_h = np.asarray(fitter.correction_on_points(fit, held), dtype=float)
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        logger.warning("held-out scoring failed: %s", exc)
        return None
    e_ref_h = np.array([float(p.e_ref) for p in held])
    e_mm_h = np.array([float(p.e_mm) for p in held])
    model_h = e_mm_h + corr_h
    if not np.all(np.isfinite(model_h)):
        return None

    if offset == "heldout":
        shift = float(np.mean(e_ref_h - model_h))
    else:
        train = _usable_for_scoring(train_points)
        if not train:
            return None
        try:
            corr_t = np.asarray(
                fitter.correction_on_points(fit, train), dtype=float
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "held-out scoring failed on the training set: %s", exc
            )
            return None
        e_ref_t = np.array([float(p.e_ref) for p in train])
        e_mm_t = np.array([float(p.e_mm) for p in train])
        resid_t = e_ref_t - (e_mm_t + corr_t)
        if not np.all(np.isfinite(resid_t)):
            return None
        shift = float(np.mean(resid_t))
    resid = e_ref_h - model_h - shift
    return float(np.sqrt(np.mean(resid ** 2)))


# ==========================================================================
# the active loop
# ==========================================================================


@dataclass
class ActiveLoopSettings:
    """Every loop knob, with the documented default and its justification.

    Attributes
    ----------
    batch_size
        Points per iteration; independent, so computed in parallel.
        Default 4 (DESIGN section 5).
    n_workers
        Worker processes.  Default 1 (in-process, fully deterministic).
        Set to the number of free cores for real work; each worker is forced
        single-threaded by :func:`_init_worker`.
    mp_context
        ``"spawn"`` (default).  ``fork`` + an already-initialised torch model
        is a classic deadlock.
    n_min_factor
        ``n_min = ceil(n_min_factor * fitter.n_free_params)``.  Default
        **2.0**: ``2 * n_free_params``, which with the default ``gaff``
        basis is about ``4*d*nmax``, the thesis's "comfortable" threshold
        (its hard minimum ``2*d*nmax`` is the parameter count itself).
    n_min
        Explicit override of the above.
    max_points
        Hard cap on **successful** points.  Default ``30*d*nmax``
        (5x the ``6*d*nmax`` guideline) -- a safety stop, not a target.
    max_attempts
        Hard cap on attempted points, so a systematically failing setup
        cannot loop forever.  Default ``3 * max_points + 50``.
    max_consecutive_failures
        Stop if this many points fail in a row (default 20): something is
        wrong with the setup, not with the individual points.
    refit_every
        Refit after every ``refit_every`` iterations.  Default 1 (refit after
        every batch), as in the thesis's incremental build-up.
    use_warm_start_hint
        Pass the nearest already-optimized point to the geometry source.
        Default **False**: it makes the result depend on the order points
        were computed in, which costs reproducibility.  Agent A's warm-start
        strategy turns it on deliberately.
    nmax
        Periodicity count used for the ``2/4/6 * d * nmax`` guideline report.
        Default 5 (the ``gaff`` basis, and the thesis's ``nmax``).
    heldout
        A :class:`HeldOutSettings` to turn the **held-out stop** on, or
        ``None`` (default) to run without a reserve.  When it is set, the
        loop partitions its points by ``point_id``, fits **only** the
        training part, and stops when the reserve's RMSE has plateaued.
        See :class:`HeldOutSplit` for why the reserve is a fair sample of
        the torus and :class:`HeldOutMonitor` for the criterion.
    point_budget_factor
        The **fallback budget**, in units of *free parameters* rather than
        as a constant: the loop stops at
        ``ceil(point_budget_factor * fitter.n_free_params)`` usable points
        even if no stopping rule has fired, and says so in
        ``DriverResult.stop_reason``.  **Default ``None``, i.e. off**: the
        calibrated value is :data:`RECOMMENDED_POINT_BUDGET_FACTOR` and has
        to be passed explicitly, because turning a new stopping behaviour on
        by default would change every run's point count during the audit for
        reasons unrelated to it.  Values below 1.25 are refused.

        Expressing it per parameter rather than as ``k * d * nmax`` is not
        cosmetic.  ``fitter.n_free_params`` is the **column count of the
        design matrix that will actually be solved**, which in ``shared``
        mode is 31 / 71 / 51 at d = 1 / 2 / 3 against ``nominal``'s 11 / 21 /
        31 -- a factor of 3.4 at d = 2 that ``2*d*nmax`` does not see at all.
        And item 3 measured a hard floor underneath it: under the shipped
        5-fold CV the full ``gaff`` basis is only *selectable* at about
        ``1.25 x`` its column count (N >= 14 / 27 / 39 ``nominal``,
        39 / 89 / 64 ``shared``), so any budget below ``1.25 x
        n_free_params`` silently caps the model the search may choose.
        :attr:`ActiveLoop.point_budget` therefore also accounts for the
        held-out fraction -- reserved points are not fitted, so they do not
        count towards that floor -- and
        :meth:`ActiveLoop.budget_respects_cv_floor` reports whether the
        resulting budget clears it instead of leaving the user to work it
        out.

        **What the per-parameter form does NOT fix, measured.** The points a
        surface needs are set by the volume of the torus, i.e. by ``d``; the
        ``shared`` column count is set by the molecule's torsion inventory
        and is not even monotone in ``d`` (butanol has 7 parameter sets and
        71 columns at d = 2, ccssco has 5 and 51 at d = 3).  So the two do
        not track each other, and no single factor can be right at every
        ``d``.  Measured N to come within 0.1 kcal/mol of the full-grid
        floor, in units of ``n_free_params``: **0.8 / 1.8 / 6.2**
        (``nominal``, d = 1 / 2 / 3) and 0.2 / 1.8 / *never reached*
        (``shared``).  Where the held-out rule actually stops, same units:
        9.3 / 7.0 (``nominal``, d = 2 / 3) and 2.8 / 4.3 (``shared``).

        The default is therefore a compromise and is labelled as one: it
        clears item 3's floor by 3.2x and reproduces the d = 3 ``shared``
        held-out stop to within about 10% (245 against 217), while
        over-shooting d = 2 by about 70% (341 against 201).  The budget is a
        fallback for when a stopping rule cannot fire -- which with the
        shipped reserve of 30 means N < 180 -- not a substitute for one.
    point_budget
        Explicit override of the above, in points.
    """

    batch_size: int = 4
    n_workers: int = 1
    mp_context: str = "spawn"
    n_min_factor: float = 2.0
    n_min: Optional[int] = None
    max_points: Optional[int] = None
    max_attempts: Optional[int] = None
    max_consecutive_failures: int = 20
    refit_every: int = 1
    use_warm_start_hint: bool = False
    nmax: int = 5
    log_every: int = 1
    rebuild_convergence_on_resume: bool = True
    resume_refit_max: int = 400
    heldout: Optional[HeldOutSettings] = None
    point_budget_factor: Optional[float] = None
    point_budget: Optional[int] = None

    def __post_init__(self) -> None:
        if (
            self.point_budget_factor is not None
            and float(self.point_budget_factor) < 1.25
        ):
            raise ValueError(
                f"point_budget_factor={self.point_budget_factor} is below the "
                "1.25x column count at which item 3 measured the full gaff "
                "basis to become CV-selectable at all; a budget under it caps "
                "the model the greedy search may choose, and nothing reports "
                "that it was capped rather than rejected on merit"
            )


@dataclass
class IterationRecord:
    """One logged iteration: counts, fit quality, every criterion."""

    iteration: int
    n_attempted: int
    n_ok: int
    n_failed: int
    n_new: int
    n_new_failed: int
    fitted: bool = False
    rmse_train: Optional[float] = None
    rmse_cv: Optional[float] = None
    rank: Optional[int] = None
    condition_number: Optional[float] = None
    rank_deficient: Optional[bool] = None
    convergence: Optional[ConvergenceState] = None
    heldout: Optional[HeldOutState] = None
    wall_time: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        out = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("convergence", "heldout")
        }
        if self.convergence is not None:
            c = self.convergence
            out.update(
                {
                    "corr_change": c.corr_change,
                    "corr_change_window": c.corr_change_window,
                    "corr_ok": c.corr_ok,
                    "cv_improvement": c.cv_improvement,
                    "cv_ok": c.cv_ok,
                    "converged": c.converged,
                }
            )
        if self.heldout is not None:
            h = self.heldout
            out.update(
                {
                    "heldout_rmse": h.rmse,
                    "heldout_improvement": h.improvement,
                    "heldout_ok": h.ok,
                    "n_train": h.n_train,
                    "n_heldout": h.n_heldout,
                }
            )
        return out


@dataclass
class DriverResult:
    """Outcome of an active-loop run."""

    fit: Optional[FitResult]
    points: List[SamplePoint]
    history: List[IterationRecord]
    converged: bool
    stop_reason: str
    n_attempted: int
    n_ok: int
    n_failed: int
    failure_reasons: Dict[str, int]
    guidelines: Dict[str, Any]
    sampler_state: Dict[str, Any]
    wall_time: float
    final_convergence: Optional[ConvergenceState] = None
    final_heldout: Optional[HeldOutState] = None
    heldout_state: Optional[Dict[str, Any]] = None
    #: ``point_id``s reserved and never fitted, so the claim is auditable
    #: from the result rather than taken on trust
    heldout_point_ids: Optional[List[int]] = None

    def report(self) -> str:
        """A human-readable summary, including the honest failure account."""
        g = self.guidelines
        lines = [
            "ParametrizANI2 active loop",
            f"  stop reason        : {self.stop_reason}",
            f"  converged          : {self.converged}",
            f"  points attempted   : {self.n_attempted}",
            f"  points usable (ok) : {self.n_ok}",
            f"  points failed      : {self.n_failed}",
        ]
        if self.failure_reasons:
            lines.append("  failure reasons    :")
            for reason, count in sorted(
                self.failure_reasons.items(), key=lambda kv: -kv[1]
            ):
                lines.append(f"      {count:5d}  {reason}")
        else:
            lines.append("  failure reasons    : none")
        lines += [
            f"  free parameters    : {g.get('n_free_params')}",
            f"  n_min (first fit)  : {g.get('n_min')}",
            "  thesis guidelines  : "
            f"2*d*nmax={g.get('two_d_nmax')} (hard minimum), "
            f"4*d*nmax={g.get('four_d_nmax')} (beats GAFF), "
            f"6*d*nmax={g.get('six_d_nmax')} (reasonable without exception)",
            f"  guidelines reached : {g.get('reached')}",
            f"  full grid would be : {g.get('full_grid_points')} points "
            f"at {g.get('full_grid_step_deg')} deg",
        ]
        if self.fit is not None:
            lines += [
                f"  RMSE train         : {self.fit.rmse_train:.4f} kcal/mol",
                "  RMSE cv            : "
                + (
                    "n/a"
                    if self.fit.rmse_cv is None
                    else f"{self.fit.rmse_cv:.4f} kcal/mol"
                ),
                f"  rank / cond        : {self.fit.rank} / "
                f"{self.fit.condition_number:.3e}",
            ]
            for w in self.fit.warnings:
                lines.append(f"  WARNING            : {w}")
        if self.final_convergence is not None:
            lines.append(f"  convergence        : {self.final_convergence.describe()}")
            for note in self.final_convergence.notes:
                lines.append(f"      note: {note}")
        if self.heldout_state is not None:
            h = self.heldout_state
            lines.append(
                "  held-out reserve   : "
                f"{len(self.heldout_point_ids or [])} point(s), "
                f"{h['fraction_realised'] * 100:.1f}% "
                f"({h['assignment']}, period {h['period']}, phase {h['phase']}, "
                f"seed {h['seed']}), offset={h['offset']}"
            )
        if self.final_heldout is not None:
            lines.append(f"  held-out criterion : {self.final_heldout.describe()}")
            for note in self.final_heldout.notes:
                lines.append(f"      note: {note}")
        lines.append(f"  wall time          : {self.wall_time:.1f} s")
        return "\n".join(lines)


class ActiveLoop:
    """Drive the sample / compute / refit / test loop to convergence.

    Parameters
    ----------
    d
        Number of torsions driven simultaneously.
    fitter
        Any :class:`Fitter`.  Phase 2 passes Agent B's engine here;
        :class:`MinimalLLSFitter` is the default.
    computer / computer_factory
        A :class:`PointComputer`, or a picklable factory for it when
        ``settings.n_workers > 1``.
    sampler
        A :class:`~parametrizani2.sampling.Sampler`; the default is the
        thesis's ``grid-random`` at 15 deg.
    store
        A :class:`~parametrizani2.store.PointStore`.  Strongly recommended:
        without it nothing is persisted and a crash loses the run.  When it
        already holds points the run **resumes**: stored targets are marked
        used in the sampler, so no reference calculation is ever repeated.
    """

    def __init__(
        self,
        d: int,
        fitter: Optional[Fitter] = None,
        computer: Optional[PointComputer] = None,
        computer_factory: Optional[Callable[[], PointComputer]] = None,
        sampler: Optional[Sampler] = None,
        store: Optional[PointStore] = None,
        settings: Optional[ActiveLoopSettings] = None,
        convergence: Optional[ConvergenceSettings] = None,
    ) -> None:
        self.d = int(d)
        self.settings = settings or ActiveLoopSettings()
        self.fitter: Fitter = fitter or make_fitter(self.d)
        self.computer = computer
        self.computer_factory = computer_factory
        if self.computer is None and self.computer_factory is None:
            raise ValueError("pass computer= or computer_factory=")
        if self.settings.n_workers > 1 and self.computer_factory is None:
            raise ValueError(
                "n_workers > 1 needs a picklable computer_factory (an ANI model or "
                "an OpenMM context cannot be pickled, and must be built per worker)"
            )
        self.sampler = sampler or Sampler(
            self.d, SamplingSettings(batch_size=self.settings.batch_size)
        )
        if self.sampler.d != self.d:
            raise ValueError(
                f"sampler is d={self.sampler.d} but the loop is d={self.d}"
            )
        self.store = store
        self.monitor = ConvergenceMonitor(self.d, convergence)
        self.split: Optional[HeldOutSplit] = (
            None
            if self.settings.heldout is None
            else HeldOutSplit(self.settings.heldout)
        )
        self.heldout_monitor: Optional[HeldOutMonitor] = (
            None
            if self.settings.heldout is None
            else HeldOutMonitor(self.settings.heldout)
        )
        if self.split is not None:
            note = self.split.note_for_mode(self.sampler.settings.mode)
            if note:
                logger.warning("%s", note)
        if not getattr(self.fitter, "supports_grid_evaluation", True):
            if self.heldout_monitor is None:
                raise ValueError(
                    "this fitter cannot be evaluated on an analytic grid "
                    "(design_mode='shared': the non-driven instance angles do "
                    "not exist at an uncomputed node, DESIGN 5.2), so the "
                    "correction-change criterion cannot be computed and the "
                    "loop would have no stopping rule at all. Pass "
                    "ActiveLoopSettings(heldout=HeldOutSettings(...)) to use "
                    "the held-out stop, and/or point_budget_factor=... for the "
                    "fixed budget."
                )
            logger.info(
                "the fitter is shared-mode, so the analytic-grid "
                "correction-change criterion is NOT evaluated (DESIGN 5.2); "
                "stopping is decided by the held-out rule and the point budget"
            )
        self.points: List[SamplePoint] = []
        self.history: List[IterationRecord] = []
        self._pool = None
        self._resume_fit: Optional[FitResult] = None

    # ------------------------------------------------------------ bookkeeping

    @property
    def uses_grid_metric(self) -> bool:
        """Whether the analytic-grid correction-change criterion is evaluated."""
        return bool(getattr(self.fitter, "supports_grid_evaluation", True))

    @property
    def n_min(self) -> int:
        """Points required before the first fit."""
        if self.settings.n_min is not None:
            return int(self.settings.n_min)
        return int(math.ceil(self.settings.n_min_factor * self.fitter.n_free_params))

    @property
    def max_points(self) -> int:
        if self.settings.max_points is not None:
            return int(self.settings.max_points)
        return int(30 * self.d * self.settings.nmax)

    @property
    def point_budget(self) -> Optional[int]:
        """The fallback budget in **total** usable points, or ``None``.

        ``ceil(factor * n_free_params)``, inflated by ``1/(1 - heldout
        fraction)`` when a reserve is in use so that the *training* set still
        gets ``factor * n_free_params`` points.  That matters because the
        floor the factor has to clear -- item 3's ``~1.25 x`` column count
        for the full basis to be CV-selectable at all -- is a floor on the
        number of points **in the fit**, and a reserved point is not one.
        """
        if self.settings.point_budget is not None:
            return int(self.settings.point_budget)
        factor = self.settings.point_budget_factor
        if factor is None:
            return None
        n_train = float(factor) * float(self.fitter.n_free_params)
        if self.split is not None:
            n_train /= 1.0 - self.split.realised_fraction
        return int(math.ceil(n_train))

    def budget_respects_cv_floor(self, cv_factor: float = 1.25) -> Dict[str, Any]:
        """Does :attr:`point_budget` leave enough points for the full basis?

        Item 3 measured that under the shipped ``n_folds = 5`` the full
        ``gaff`` basis becomes selectable only at about ``1.25 x`` its column
        count, and that a candidate wider than ``n - ceil(n/k)`` columns is
        scored ``inf`` and silently never chosen.  This reports the
        comparison instead of leaving it implicit.
        """
        budget = self.point_budget
        n_cols = int(self.fitter.n_free_params)
        floor = int(math.ceil(float(cv_factor) * n_cols))
        n_train = (
            None
            if budget is None
            else int(
                math.floor(
                    budget
                    * (
                        1.0
                        if self.split is None
                        else 1.0 - self.split.realised_fraction
                    )
                )
            )
        )
        return {
            "point_budget": budget,
            "n_free_params": n_cols,
            "cv_selectability_floor": floor,
            "n_train_at_budget": n_train,
            "respects_floor": None if n_train is None else bool(n_train >= floor),
            "cv_fold_ceiling_at_budget": (
                None
                if n_train is None
                else int(n_train - math.ceil(n_train / 5.0))
            ),
        }

    @property
    def max_attempts(self) -> int:
        if self.settings.max_attempts is not None:
            return int(self.settings.max_attempts)
        return int(3 * self.max_points + 50)

    def guidelines(self) -> Dict[str, Any]:
        """The thesis's point-count guidelines, against the observed counts."""
        nmax = int(self.settings.nmax)
        two, four, six = 2 * self.d * nmax, 4 * self.d * nmax, 6 * self.d * nmax
        n_ok = sum(1 for p in self.points if p.ok)
        reached = [
            label
            for label, value in (("2*d*nmax", two), ("4*d*nmax", four), ("6*d*nmax", six))
            if n_ok >= value
        ]
        step = self.sampler.settings.grid_step_deg
        try:
            full = int(round(360.0 / step)) ** self.d
        except Exception:  # pragma: no cover
            full = None
        return {
            "d": self.d,
            "nmax": nmax,
            "n_free_params": int(self.fitter.n_free_params),
            "n_min": self.n_min,
            "max_points": self.max_points,
            "two_d_nmax": two,
            "four_d_nmax": four,
            "six_d_nmax": six,
            "n_ok": n_ok,
            "reached": reached or ["none"],
            "full_grid_points": full,
            "full_grid_step_deg": step,
            # the budget guideline that is expressed per free parameter, and
            # the item-3 floor it has to clear (see budget_respects_cv_floor)
            "point_budget": self.point_budget,
            "point_budget_factor": self.settings.point_budget_factor,
            "cv_floor": self.budget_respects_cv_floor(),
            "design_mode": getattr(self.fitter, "design_mode", "nominal"),
            "grid_metric_evaluated": self.uses_grid_metric,
            "heldout": None if self.split is None else self.split.state(),
        }

    def _resume(self) -> None:
        if self.store is None:
            return
        stored = self.store.points
        if not stored:
            return
        self.points = list(stored)
        n_on_grid = self.sampler.mark_used([p.target for p in stored])
        n_ok = sum(1 for p in stored if p.ok)
        logger.info(
            "resuming from %s: %d stored point(s) (%d ok, %d failed), "
            "%d marked on the sampling grid",
            self.store.root, len(stored), n_ok, len(stored) - n_ok, n_on_grid,
        )
        if self.settings.rebuild_convergence_on_resume:
            self._rebuild_convergence_history()

    def _rebuild_convergence_history(self) -> int:
        """Replay the refits an uninterrupted run would have done.

        The convergence state is a function of the *sequence* of fits, not of
        the final point set, so a naive resume would start the window from
        scratch and keep sampling long past convergence.  Refitting is purely
        analytic (no chemistry), so the history is simply replayed on growing
        prefixes of the stored points, at the same cadence the live loop
        uses.  Capped by ``settings.resume_refit_max``; above the cap the
        replay is skipped and a warning is logged rather than silently
        producing a different stopping point.
        """
        step = max(1, int(self.settings.batch_size) * max(1, int(self.settings.refit_every)))
        ordered = sorted(self.points, key=lambda p: p.point_id)
        prefixes: List[int] = []
        n_ok_running = 0
        for i, p in enumerate(ordered, start=1):
            if p.ok:
                n_ok_running += 1
            if n_ok_running >= self.n_min and i % step == 0:
                prefixes.append(i)
        if not prefixes:
            return 0
        if len(prefixes) > int(self.settings.resume_refit_max):
            logger.warning(
                "resume: %d replay refits needed but resume_refit_max=%d; the "
                "convergence window starts empty, so this run may add more points "
                "than an uninterrupted one would",
                len(prefixes), self.settings.resume_refit_max,
            )
            return 0
        done = 0
        for cut in prefixes:
            subset = ordered[:cut]
            try:
                fit, _conv, _ho = self._refit_and_test(subset)
            except HeldOutLeak:
                # a leak is never a "this refit did not work out" -- it means
                # the reserve is not a reserve, so it must not be swallowed
                # by the broad handler below
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("resume replay refit at %d point(s) failed: %s", cut, exc)
                continue
            self._resume_fit = fit
            done += 1
        logger.info("resume: replayed %d refit(s) to rebuild the convergence window", done)
        return done

    # --------------------------------------------------------------- refitting

    def _refit_and_test(
        self, points: Sequence[SamplePoint]
    ) -> Tuple[FitResult, Optional[ConvergenceState], Optional[HeldOutState]]:
        """Fit the **training** points and update every live criterion.

        This is the single place a fit is produced, so the held-out reserve
        cannot leak in by one caller forgetting to partition: the reserve is
        removed here, once, and :func:`assert_no_leak` re-checks it against
        the fitted point ids afterwards.
        """
        if self.split is None:
            train, held = list(points), []
        else:
            train, held = self.split.partition(points)
        fit = self.fitter.fit(train)
        assert_no_leak(fit, train, held)

        conv: Optional[ConvergenceState] = None
        if self.uses_grid_metric:
            conv = self.monitor.update(
                fit, self.fitter, sum(1 for p in train if p.ok)
            )
        ho: Optional[HeldOutState] = None
        if self.heldout_monitor is not None:
            score = heldout_rmse(
                fit,
                self.fitter,
                train,
                held,
                offset=self.heldout_monitor.settings.offset,
            )
            ho = self.heldout_monitor.update(
                score,
                n_train=sum(1 for p in train if p.ok),
                n_heldout=len(_usable_for_scoring(held)),
            )
        return fit, conv, ho

    def _next_point_id(self) -> int:
        if self.store is not None:
            return self.store.next_point_id()
        return (max((p.point_id for p in self.points), default=-1)) + 1

    def _hint_for(self, target: Sequence[float]) -> Optional[GeometryHint]:
        if not self.settings.use_warm_start_hint:
            return None
        best: Optional[GeometryHint] = None
        best_dist = float("inf")
        for p in self.points:
            if not p.ok:
                continue
            geom = p.geom_ref if p.geom_ref is not None else p.geom_mm
            if geom is None:
                continue
            dist = periodic_distance(p.target, target)
            if dist < best_dist:
                best_dist = dist
                best = GeometryHint(
                    target=tuple(float(x) for x in p.target),
                    positions=np.asarray(geom, dtype=float),
                    distance_deg=dist,
                )
        return best

    # ------------------------------------------------------------------- run

    def _run_batch(self, targets: Sequence[Sequence[float]]) -> List[SamplePoint]:
        ids = []
        next_id = self._next_point_id()
        for i in range(len(targets)):
            ids.append(next_id + i)
        hints = [self._hint_for(t) for t in targets]
        if self.settings.n_workers > 1:
            if self._pool is None:
                self._pool = make_pool(
                    self.computer_factory,
                    self.settings.n_workers,
                    self.settings.mp_context,
                )
            return compute_points(
                targets, ids, hints=hints,
                n_workers=self.settings.n_workers, pool=self._pool,
            )
        return compute_points(
            targets, ids, computer=self.computer,
            computer_factory=self.computer_factory, hints=hints, n_workers=1,
        )

    def close(self) -> None:
        """Shut the worker pool down.  Safe to call more than once."""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def run(self) -> DriverResult:
        """Run the loop until convergence, the hard cap, or an honest stop."""
        t_start = time.time()
        self._resume()
        stop_reason = ""
        last_state: Optional[ConvergenceState] = (
            self.monitor.states[-1] if self.monitor.states else None
        )
        last_heldout: Optional[HeldOutState] = (
            self.heldout_monitor.states[-1]
            if self.heldout_monitor is not None and self.heldout_monitor.states
            else None
        )
        fit: Optional[FitResult] = self._resume_fit
        consecutive_failures = 0
        iteration = 0
        budget = self.point_budget

        try:
            while True:
                if last_state is not None and last_state.converged:
                    stop_reason = (
                        "already converged on the stored points (convergence window "
                        "rebuilt on resume)"
                        if iteration == 0
                        else "converged"
                    )
                    break
                if last_heldout is not None and last_heldout.converged:
                    stop_reason = (
                        "already converged on the stored points (held-out window "
                        "rebuilt on resume)"
                        if iteration == 0
                        else "converged"
                    )
                    break
                n_ok = sum(1 for p in self.points if p.ok)
                if budget is not None and n_ok >= budget:
                    stop_reason = (
                        f"point budget reached ({budget} usable points = "
                        f"{self.settings.point_budget_factor} x "
                        f"{self.fitter.n_free_params} free parameters"
                        + (
                            ""
                            if self.split is None
                            else f", inflated for a "
                            f"{self.split.realised_fraction * 100:.1f}% held-out "
                            "reserve"
                        )
                        + ") without any stopping rule firing; this is the "
                        "documented fallback, not a convergence claim"
                    )
                    break
                if n_ok >= self.max_points:
                    stop_reason = f"hard cap on points reached (max_points={self.max_points})"
                    break
                if len(self.points) >= self.max_attempts:
                    stop_reason = (
                        f"hard cap on attempts reached (max_attempts={self.max_attempts}); "
                        f"only {n_ok} of {len(self.points)} attempts were usable"
                    )
                    break
                if consecutive_failures >= self.settings.max_consecutive_failures:
                    stop_reason = (
                        f"{consecutive_failures} consecutive failures "
                        f"(max_consecutive_failures="
                        f"{self.settings.max_consecutive_failures}); the setup is broken, "
                        "not the points"
                    )
                    break

                cap = self.max_points if budget is None else min(self.max_points, budget)
                want = min(self.settings.batch_size, max(1, cap - n_ok))
                try:
                    targets = self.sampler.next_batch(want)
                except SamplerExhausted as exc:
                    stop_reason = f"sampler exhausted: {exc}"
                    break
                if not targets:
                    stop_reason = "sampler returned no further candidate points"
                    break

                iteration += 1
                t_iter = time.time()
                new_points = self._run_batch(targets)
                for p in new_points:
                    if self.store is not None:
                        self.store.append(p)
                    self.points.append(p)
                    consecutive_failures = 0 if p.ok else consecutive_failures + 1

                n_ok = sum(1 for p in self.points if p.ok)
                n_new_failed = sum(1 for p in new_points if not p.ok)
                record = IterationRecord(
                    iteration=iteration,
                    n_attempted=len(self.points),
                    n_ok=n_ok,
                    n_failed=len(self.points) - n_ok,
                    n_new=len(new_points),
                    n_new_failed=n_new_failed,
                )

                do_fit = (
                    n_ok >= self.n_min
                    and iteration % max(1, self.settings.refit_every) == 0
                )
                if do_fit:
                    try:
                        fit, conv, ho = self._refit_and_test(self.points)
                    except HeldOutLeak:
                        raise
                    except Exception as exc:  # noqa: BLE001 - reported, not hidden
                        logger.warning("refit failed at N=%d: %s", n_ok, exc)
                        record.rmse_train = None
                        record.fitted = False
                    else:
                        record.fitted = True
                        record.rmse_train = fit.rmse_train
                        record.rmse_cv = fit.rmse_cv
                        record.rank = fit.rank
                        record.condition_number = fit.condition_number
                        record.rank_deficient = fit.rank_deficient
                        if conv is not None:
                            last_state = conv
                            record.convergence = conv
                        if ho is not None:
                            last_heldout = ho
                            record.heldout = ho

                record.wall_time = time.time() - t_iter
                self.history.append(record)
                if iteration % max(1, self.settings.log_every) == 0:
                    described = [
                        s.describe()
                        for s in (last_state, last_heldout)
                        if s is not None
                    ]
                    logger.info(
                        "iter %d: N=%d ok, %d failed%s",
                        iteration, n_ok, record.n_failed,
                        "".join(" | " + d for d in described),
                    )

                if last_state is not None and last_state.converged:
                    stop_reason = (
                        "converged: the fitted correction changed by less than "
                        f"{self.monitor.settings.tol_kcal} kcal/mol on all "
                        f"{self.monitor.n_grid_nodes} grid nodes over the last "
                        f"{self.monitor.settings.window} refits, and the CV RMSE has "
                        "stopped improving"
                    )
                    break
                if last_heldout is not None and last_heldout.converged:
                    hs = self.heldout_monitor.settings
                    stop_reason = (
                        "converged: the RMSE on the "
                        f"{last_heldout.n_heldout} held-out point(s), which were "
                        "never fitted, improved by "
                        f"{last_heldout.improvement:.5f} < {hs.tol_kcal} kcal/mol "
                        f"over the last {hs.window} refits"
                    )
                    break
        finally:
            self.close()

        n_ok = sum(1 for p in self.points if p.ok)
        failure_reasons: Dict[str, int] = {}
        for p in self.points:
            if p.ok:
                continue
            key = p.reason or "unspecified"
            failure_reasons[key] = failure_reasons.get(key, 0) + 1

        if fit is None and n_ok >= self.fitter.n_free_params:
            # make sure the caller always gets the best available fit -- still
            # trained on the training points only, so the reserve stays clean
            try:
                fit, _conv, _ho = self._refit_and_test(self.points)
            except HeldOutLeak:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("final refit failed: %s", exc)

        held_ids = (
            None
            if self.split is None
            else sorted(
                int(p.point_id)
                for p in self.points
                if self.split.is_heldout(p.point_id)
            )
        )
        return DriverResult(
            fit=fit,
            points=list(self.points),
            history=list(self.history),
            converged=bool(
                (last_state is not None and last_state.converged)
                or (last_heldout is not None and last_heldout.converged)
            ),
            stop_reason=stop_reason or "loop ended",
            n_attempted=len(self.points),
            n_ok=n_ok,
            n_failed=len(self.points) - n_ok,
            failure_reasons=failure_reasons,
            guidelines=self.guidelines(),
            sampler_state=self.sampler.state(),
            wall_time=time.time() - t_start,
            final_convergence=last_state,
            final_heldout=last_heldout,
            heldout_state=None if self.split is None else self.split.state(),
            heldout_point_ids=held_ids,
        )


# ==========================================================================
# default, backend-free implementation: an analytic surface
# ==========================================================================


@dataclass
class SyntheticSurface:
    """An analytic ``d``-dimensional surface with a *known* answer.

    Implements :class:`GeometrySource`, :class:`ReferenceEngine` **and**
    :class:`MMEngine`, so the whole loop runs with no RDKit, no OpenMM and no
    ML potential.  Used as the default implementation and by the tests.

    By construction::

        E_MM(phi)  = mm_scale * [ sum_i cos(2 phi_i + 0.3) / 2
                                  + sum_{i<j} cos(phi_i - phi_j) / 4 ]
        E_ref(phi) = E_MM(phi) + offset
                     + sum_q sum_n A_qn cos(n phi_q - delta_qn)

    so ``E_ref - E_MM`` is *exactly* the additive Fourier series the fitter
    is supposed to recover: a correct fitter returns ``amplitudes`` and
    ``phases`` to least-squares precision, and the residual RMSE is 0 (plus
    ``noise``).  ``E_MM`` is deliberately coupled across the dihedrals, as
    the real one is (DESIGN section 1).

    Attributes
    ----------
    amplitudes / phases
        ``{(dihedral_index, periodicity): value}``; a random, reproducible
        set is drawn from ``seed`` when not given.
    angle_jitter_deg
        Mimics the fact that the reference and MM sides relax independently,
        so their achieved angles differ slightly from the target.  The jitter
        is a deterministic function of the target, so a point computed twice
        gives the same answer (no hysteresis).
    noise
        Gaussian noise (kcal/mol) on ``E_ref``, also deterministic in the
        target.
    fail_prob
        Fraction of points that fail, chosen deterministically from the
        target, to exercise the failure accounting.
    fail_stage
        ``"reference"``, ``"mm"``, ``"geometry"`` or ``"raise"``.
    """

    d: int
    amplitudes: Optional[Dict[Tuple[int, int], float]] = None
    phases: Optional[Dict[Tuple[int, int], float]] = None
    periodicities: Tuple[int, ...] = (1, 2, 3, 4, 6)
    offset: float = 7.5
    mm_scale: float = 1.0
    angle_jitter_deg: float = 0.0
    noise: float = 0.0
    fail_prob: float = 0.0
    fail_stage: str = "reference"
    seed: int = 1234
    name: str = "synthetic"

    def __post_init__(self) -> None:
        if self.amplitudes is None or self.phases is None:
            rng = np.random.default_rng(self.seed)
            amps: Dict[Tuple[int, int], float] = {}
            phs: Dict[Tuple[int, int], float] = {}
            for q in range(self.d):
                for n in self.periodicities:
                    amps[(q, int(n))] = float(rng.uniform(0.05, 1.5))
                    phs[(q, int(n))] = float(rng.uniform(0.0, 360.0))
            self.amplitudes = amps if self.amplitudes is None else self.amplitudes
            self.phases = phs if self.phases is None else self.phases

    # -- the analytic surface --------------------------------------------

    def correction(self, angles) -> np.ndarray:
        """The planted torsion correction, ``E_ref - E_MM - offset``."""
        a = np.atleast_2d(np.asarray(angles, dtype=float))
        out = np.zeros(a.shape[0])
        for (q, n), amp in self.amplitudes.items():
            delta = self.phases[(q, n)]
            out += amp * np.cos(np.radians(n * a[:, q] - delta))
        return out

    def e_mm(self, angles) -> np.ndarray:
        a = np.atleast_2d(np.asarray(angles, dtype=float))
        rad = np.radians(a)
        out = 0.5 * np.sum(np.cos(2 * rad + 0.3), axis=1)
        for i in range(self.d):
            for j in range(i + 1, self.d):
                out += 0.25 * np.cos(rad[:, i] - rad[:, j])
        return self.mm_scale * out

    def e_ref(self, angles) -> np.ndarray:
        return self.e_mm(angles) + self.offset + self.correction(angles)

    # -- deterministic pseudo-randomness keyed by the target -------------

    def _rng_for(self, target: Sequence[float]) -> np.random.Generator:
        key = tuple(round(float(x), 6) for x in target)
        return np.random.default_rng(abs(hash((self.seed,) + key)) % (2 ** 63))

    def _achieved(self, target: Sequence[float], which: str) -> np.ndarray:
        t = wrap_deg(np.asarray(target, dtype=float))
        if self.angle_jitter_deg <= 0:
            return t
        rng = np.random.default_rng(
            abs(hash((self.seed, which) + tuple(round(float(x), 6) for x in t)))
            % (2 ** 63)
        )
        return wrap_deg(t + rng.normal(0.0, self.angle_jitter_deg, t.shape))

    def _fails(self, target: Sequence[float]) -> bool:
        if self.fail_prob <= 0:
            return False
        return bool(self._rng_for(target).random() < self.fail_prob)

    # -- protocol implementations ----------------------------------------

    def geometry_at(
        self, target: Sequence[float], hint: Optional[GeometryHint] = None
    ) -> np.ndarray:
        """A fake geometry: row ``i`` encodes dihedral ``i``'s target value."""
        if self.fail_stage == "geometry" and self._fails(target):
            raise RuntimeError("synthetic geometry failure")
        if self.fail_stage == "raise" and self._fails(target):
            raise ValueError("synthetic unexpected exception")
        t = wrap_deg(np.asarray(target, dtype=float))
        pos = np.zeros((self.d + 1, 3), dtype=float)
        pos[: self.d, 0] = t
        pos[self.d, 0] = float(np.sum(t))
        return pos

    def optimize(
        self, target: Sequence[float], positions: np.ndarray
    ) -> ReferenceOutcome:
        if self.fail_stage == "reference" and self._fails(target):
            return ReferenceOutcome(ok=False, reason="synthetic non-convergence")
        ang = self._achieved(target, "ref")
        e = float(self.e_ref(ang[None, :])[0])
        if self.noise > 0:
            e += float(self._rng_for(target).normal(0.0, self.noise))
        pos = np.asarray(positions, dtype=float).copy()
        pos[: self.d, 0] = ang
        return ReferenceOutcome(
            ok=True,
            e_ref=e,
            positions=pos,
            angles=tuple(float(x) for x in ang),
            meta={"backend": "synthetic"},
        )

    def minimize(self, target: Sequence[float], positions: np.ndarray) -> MMOutcome:
        if self.fail_stage == "mm" and self._fails(target):
            return MMOutcome(ok=False, reason="synthetic MM non-convergence")
        ang = self._achieved(target, "mm")
        e = float(self.e_mm(ang[None, :])[0])
        pos = np.asarray(positions, dtype=float).copy()
        pos[: self.d, 0] = ang
        return MMOutcome(
            ok=True,
            e_mm=e,
            e_restraint=0.0,
            positions=pos,
            angles=tuple(float(x) for x in ang),
            angles_instances={i: float(ang[i]) for i in range(self.d)},
            meta={"backend": "synthetic"},
        )

    # -- convenience ------------------------------------------------------

    def computer(self) -> PointComputer:
        """A :class:`PointComputer` using this surface for all three stages."""
        return PointComputer(self, self, self, strategy="synthetic")

    def planted_terms(self) -> Dict[Tuple[int, int], Tuple[float, float]]:
        """``{(q, n): (amplitude, phase_deg)}`` -- the answer to recover."""
        return {
            k: (float(self.amplitudes[k]), float(self.phases[k]) % 360.0)
            for k in self.amplitudes
        }


def synthetic_computer_factory(
    d: int = 2, **kwargs: Any
) -> Callable[[], PointComputer]:
    """A picklable factory for a :class:`SyntheticSurface` computer."""
    return _SyntheticFactory(d=d, kwargs=kwargs)


@dataclass
class _SyntheticFactory:
    """Module-level (hence picklable) factory for the synthetic computer."""

    d: int
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def __call__(self) -> PointComputer:
        return SyntheticSurface(d=self.d, **self.kwargs).computer()
