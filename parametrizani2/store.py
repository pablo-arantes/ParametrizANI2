"""
Persistent, crash-safe store for computed surface points.

Every reference calculation is expensive and must never be repeated.  This
module is the only thing standing between a crashed run and hours of lost
ANI/QM time, so it is deliberately boring:

``<root>/meta.json``
    Run metadata, written atomically (temp file + ``os.replace``): the
    molecule, the driven dihedrals, the torsion-instance list, the sampling
    settings, the reference/MM settings, ``natoms``, and the package version.
    Anything needed to interpret the table, and nothing that changes as the
    run proceeds.

``<root>/points.jsonl``
    One JSON object per computed point, **append-only**, flushed and
    ``fsync``-ed after every point.  A crash can only ever truncate the last
    line; a partial last line is detected on open, discarded, counted and
    logged.  Numbers only -- no geometry -- so the file stays small and
    greppable.

``<root>/geoms.bin``
    Fixed-stride raw ``float64`` geometry records, two per point (reference
    side and MM side), ``natoms x 3`` each, appended and ``fsync``-ed before
    the matching JSON line is written.  A torn record is truncated away on
    open; the affected point keeps its energies and loses only its
    coordinates, which is recorded in the recovery report.

Why this and not Parquet: no extra dependency (the package core is numpy +
scipy), append-per-point durability without a rewrite, and a table a human
can read with ``head``.  :meth:`PointStore.to_npz` exports a single
compressed NPZ for publication/sharing, and :func:`load_npz` reads it back.

Resume semantics
----------------
* :meth:`PointStore.open_or_create` loads every stored point, including
  failures, and reports the next free ``point_id``.
* The driver feeds the stored targets to
  :meth:`parametrizani2.sampling.Sampler.mark_used`, so a resumed run never
  re-draws a point it already has.
* **A refit with different settings costs nothing.**  Both energies, the
  achieved angles on both sides, every torsion-instance angle and both
  geometries are stored, so any later fit -- different basis, different
  ``angle_source``, different weights -- reads the table and does no
  chemistry at all.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import SamplePoint, wrap_deg

__all__ = [
    "StoreRecovery",
    "PointStore",
    "load_npz",
]

logger = logging.getLogger(__name__)

META_NAME = "meta.json"
POINTS_NAME = "points.jsonl"
GEOMS_NAME = "geoms.bin"

#: Bumped if the on-disk layout changes incompatibly.
FORMAT_VERSION = 1

#: meta keys that must agree when an existing store is reopened; a mismatch
#: is an error, never a silent merge of incompatible runs.
_COMPAT_KEYS = ("format_version", "natoms", "d", "molecule", "dihedrals")


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays and tuples into JSON-safe Python."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return str(obj)


def _atomic_write_text(path: str, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file in the same dir)."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass
class StoreRecovery:
    """What had to be repaired when the store was opened.

    Every field is a count of something that was *not* silently ignored.
    """

    truncated_json_lines: int = 0
    unparsable_json_lines: int = 0
    truncated_geometry_bytes: int = 0
    points_missing_geometry: int = 0
    duplicate_point_ids: int = 0

    @property
    def clean(self) -> bool:
        return (
            self.truncated_json_lines == 0
            and self.unparsable_json_lines == 0
            and self.truncated_geometry_bytes == 0
            and self.points_missing_geometry == 0
            and self.duplicate_point_ids == 0
        )

    def summary(self) -> str:
        if self.clean:
            return "store opened clean"
        return (
            "store recovery: "
            f"{self.truncated_json_lines} truncated line(s), "
            f"{self.unparsable_json_lines} unparsable line(s), "
            f"{self.truncated_geometry_bytes} stray geometry byte(s), "
            f"{self.points_missing_geometry} point(s) without coordinates, "
            f"{self.duplicate_point_ids} duplicate point id(s)"
        )


class PointStore:
    """Append-only table of :class:`~parametrizani2.types.SamplePoint`.

    Use :meth:`open_or_create` (resume-friendly) in normal code.  The store
    is a context manager; file handles are kept open for appending and are
    ``fsync``-ed after every point.
    """

    # ------------------------------------------------------------ lifecycle

    def __init__(
        self,
        root: str,
        meta: Dict[str, Any],
        natoms: Optional[int],
        load_geometries: bool = True,
    ) -> None:
        self.root = os.path.abspath(root)
        self.meta = dict(meta)
        self.natoms = None if natoms is None else int(natoms)
        self.load_geometries = bool(load_geometries)
        self.recovery = StoreRecovery()
        self._points: List[SamplePoint] = []
        self._by_id: Dict[int, SamplePoint] = {}
        self._by_target: Dict[tuple, SamplePoint] = {}
        self._jsonl = None
        self._geoms = None
        self._closed = False

    @property
    def meta_path(self) -> str:
        return os.path.join(self.root, META_NAME)

    @property
    def points_path(self) -> str:
        return os.path.join(self.root, POINTS_NAME)

    @property
    def geoms_path(self) -> str:
        return os.path.join(self.root, GEOMS_NAME)

    @property
    def geom_stride(self) -> int:
        """Bytes per geometry record pair (reference + MM), 0 if disabled."""
        if self.natoms is None:
            return 0
        return 2 * int(self.natoms) * 3 * 8

    @classmethod
    def create(
        cls,
        root: str,
        meta: Optional[Dict[str, Any]] = None,
        natoms: Optional[int] = None,
        overwrite: bool = False,
    ) -> "PointStore":
        """Create a fresh store.  Refuses to clobber unless ``overwrite``."""
        root = os.path.abspath(root)
        existing = os.path.exists(os.path.join(root, META_NAME))
        if existing and not overwrite:
            raise FileExistsError(
                f"a store already exists at {root}; pass overwrite=True to discard it "
                "or use open_or_create() to resume"
            )
        os.makedirs(root, exist_ok=True)
        for name in (POINTS_NAME, GEOMS_NAME):
            path = os.path.join(root, name)
            if os.path.exists(path):
                os.unlink(path)
        full_meta = dict(meta or {})
        full_meta.setdefault("format_version", FORMAT_VERSION)
        full_meta["natoms"] = None if natoms is None else int(natoms)
        full_meta.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
        try:
            from . import __version__ as _v

            full_meta.setdefault("parametrizani2_version", _v)
        except Exception:  # pragma: no cover - defensive
            pass
        store = cls(root, full_meta, natoms)
        _atomic_write_text(store.meta_path, json.dumps(_jsonable(full_meta), indent=2))
        store._open_handles()
        return store

    @classmethod
    def open(cls, root: str, load_geometries: bool = True) -> "PointStore":
        """Open an existing store, repairing a truncated tail if needed.

        ``load_geometries=False`` skips reading ``geoms.bin`` into memory,
        which is what a pure refit wants: the energies and angles alone are
        enough and the coordinates can be large.
        """
        root = os.path.abspath(root)
        meta_path = os.path.join(root, META_NAME)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"no store at {root} (missing {META_NAME})")
        with open(meta_path) as fh:
            meta = json.load(fh)
        fmt = int(meta.get("format_version", FORMAT_VERSION))
        if fmt != FORMAT_VERSION:
            raise ValueError(
                f"store at {root} has format_version {fmt}, this code writes "
                f"{FORMAT_VERSION}"
            )
        store = cls(root, meta, meta.get("natoms"), load_geometries=load_geometries)
        store._repair_points()
        store._repair_geoms()
        store._load_points()
        store._open_handles()
        if not store.recovery.clean:
            logger.warning("%s: %s", root, store.recovery.summary())
        return store

    @classmethod
    def open_or_create(
        cls,
        root: str,
        meta: Optional[Dict[str, Any]] = None,
        natoms: Optional[int] = None,
        check_compatible: bool = True,
    ) -> "PointStore":
        """Resume if a store exists at ``root``, otherwise create one.

        When resuming, the compatibility keys in ``_COMPAT_KEYS`` are checked
        against ``meta`` and a mismatch raises.  Two different molecules (or
        two different dihedral selections) must never share a table.
        """
        if os.path.exists(os.path.join(os.path.abspath(root), META_NAME)):
            store = cls.open(root)
            if check_compatible and meta:
                store._check_compatible(meta, natoms)
            return store
        return cls.create(root, meta=meta, natoms=natoms)

    def _check_compatible(self, meta: Dict[str, Any], natoms: Optional[int]) -> None:
        wanted = dict(meta)
        wanted.setdefault("format_version", FORMAT_VERSION)
        if natoms is not None:
            wanted["natoms"] = int(natoms)
        bad = []
        for key in _COMPAT_KEYS:
            if key not in wanted:
                continue
            have = _jsonable(self.meta.get(key))
            want = _jsonable(wanted.get(key))
            if have != want:
                bad.append(f"{key}: stored {have!r} != requested {want!r}")
        if bad:
            raise ValueError(
                "refusing to resume an incompatible store at "
                f"{self.root}:\n  " + "\n  ".join(bad)
            )

    def _open_handles(self) -> None:
        os.makedirs(self.root, exist_ok=True)
        self._jsonl = open(self.points_path, "a", buffering=1)
        if self.geom_stride:
            self._geoms = open(self.geoms_path, "ab")

    def close(self) -> None:
        """Flush and close the file handles.  Idempotent."""
        for handle in (self._jsonl, self._geoms):
            if handle is not None:
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                except (OSError, ValueError):  # pragma: no cover - defensive
                    pass
                handle.close()
        self._jsonl = None
        self._geoms = None
        self._closed = True

    def __enter__(self) -> "PointStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- recovery

    def _repair_points(self) -> None:
        """Truncate an incomplete final line of ``points.jsonl`` *on disk*.

        A crash can only ever leave a partial last line.  Dropping it only
        in memory would not be enough: the next ``append`` would concatenate
        onto the fragment and corrupt a second, otherwise good record.  So
        the file itself is cut back to the end of the last complete line.
        """
        path = self.points_path
        if not os.path.exists(path):
            return
        size = os.path.getsize(path)
        if size == 0:
            return
        with open(path, "rb") as fh:
            raw = fh.read()
        if raw.endswith(b"\n"):
            return
        cut = raw.rfind(b"\n")
        keep = 0 if cut < 0 else cut + 1
        tail = raw[keep:]
        with open(path, "r+b") as fh:
            fh.truncate(keep)
            fh.flush()
            os.fsync(fh.fileno())
        if tail.strip():
            self.recovery.truncated_json_lines += 1
            logger.warning(
                "%s: discarded %d byte(s) of an incomplete final record",
                path, len(tail),
            )

    def _repair_geoms(self) -> None:
        """Truncate ``geoms.bin`` to a whole number of records."""
        stride = self.geom_stride
        if not stride or not os.path.exists(self.geoms_path):
            return
        size = os.path.getsize(self.geoms_path)
        extra = size % stride
        if extra:
            with open(self.geoms_path, "r+b") as fh:
                fh.truncate(size - extra)
                fh.flush()
                os.fsync(fh.fileno())
            self.recovery.truncated_geometry_bytes += int(extra)

    def _n_geom_records(self) -> int:
        stride = self.geom_stride
        if not stride or not os.path.exists(self.geoms_path):
            return 0
        return os.path.getsize(self.geoms_path) // stride

    def _load_points(self) -> None:
        if not os.path.exists(self.points_path):
            return
        with open(self.points_path, "rb") as fh:
            raw = fh.read()
        if not raw:
            return
        # _repair_points() has already cut any incomplete final line
        lines = raw.split(b"\n")
        n_geom = self._n_geom_records()
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self.recovery.unparsable_json_lines += 1
                continue
            try:
                point = self._record_to_point(rec, n_geom)
            except Exception:
                self.recovery.unparsable_json_lines += 1
                logger.warning("store: dropping unreadable record %r", rec)
                continue
            if point.point_id in self._by_id:
                self.recovery.duplicate_point_ids += 1
                # later record wins; the earlier one is replaced in place
                idx = next(
                    i for i, p in enumerate(self._points) if p.point_id == point.point_id
                )
                self._points[idx] = point
            else:
                self._points.append(point)
            self._by_id[point.point_id] = point
            self._by_target.setdefault(self._target_key(point.target), point)
        self._points.sort(key=lambda p: p.point_id)

    # ------------------------------------------------------- (de)serialising

    def _record_to_point(self, rec: Dict[str, Any], n_geom_records: int) -> SamplePoint:
        slot = rec.get("geom_slot")
        geom_ref = geom_mm = None
        if slot is not None and self.geom_stride:
            if int(slot) < n_geom_records:
                if self.load_geometries:
                    geom_ref, geom_mm = self._read_geoms(int(slot))
                    if not rec.get("has_geom_ref", False):
                        geom_ref = None
                    if not rec.get("has_geom_mm", False):
                        geom_mm = None
            elif rec.get("has_geom_ref", False) or rec.get("has_geom_mm", False):
                self.recovery.points_missing_geometry += 1
        inst = rec.get("angles_instances")
        angles_instances = (
            {int(k): float(v) for k, v in inst.items()} if inst else None
        )
        return SamplePoint(
            point_id=int(rec["point_id"]),
            target=tuple(float(x) for x in rec["target"]),
            e_ref=None if rec.get("e_ref") is None else float(rec["e_ref"]),
            angles_ref=(
                None
                if rec.get("angles_ref") is None
                else tuple(float(x) for x in rec["angles_ref"])
            ),
            geom_ref=geom_ref,
            e_mm=None if rec.get("e_mm") is None else float(rec["e_mm"]),
            e_mm_restraint=(
                None
                if rec.get("e_mm_restraint") is None
                else float(rec["e_mm_restraint"])
            ),
            angles_mm=(
                None
                if rec.get("angles_mm") is None
                else tuple(float(x) for x in rec["angles_mm"])
            ),
            geom_mm=geom_mm,
            angles_instances=angles_instances,
            ok=bool(rec.get("ok", False)),
            reason=str(rec.get("reason", "")),
            strategy=str(rec.get("strategy", "")),
            wall_time=float(rec.get("wall_time", 0.0)),
            meta=dict(rec.get("meta") or {}),
        )

    def _point_to_record(self, point: SamplePoint, slot: Optional[int]) -> Dict[str, Any]:
        return {
            "point_id": int(point.point_id),
            "target": [float(x) for x in point.target],
            "e_ref": None if point.e_ref is None else float(point.e_ref),
            "angles_ref": (
                None
                if point.angles_ref is None
                else [float(x) for x in point.angles_ref]
            ),
            "e_mm": None if point.e_mm is None else float(point.e_mm),
            "e_mm_restraint": (
                None
                if point.e_mm_restraint is None
                else float(point.e_mm_restraint)
            ),
            "angles_mm": (
                None if point.angles_mm is None else [float(x) for x in point.angles_mm]
            ),
            "angles_instances": (
                None
                if point.angles_instances is None
                else {str(int(k)): float(v) for k, v in point.angles_instances.items()}
            ),
            "ok": bool(point.ok),
            "reason": str(point.reason),
            "strategy": str(point.strategy),
            "wall_time": float(point.wall_time),
            "geom_slot": slot,
            "has_geom_ref": point.geom_ref is not None,
            "has_geom_mm": point.geom_mm is not None,
            "meta": _jsonable(point.meta or {}),
        }

    def _read_geoms(self, slot: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        n = int(self.natoms)
        count = 2 * n * 3
        with open(self.geoms_path, "rb") as fh:
            fh.seek(int(slot) * self.geom_stride)
            buf = np.frombuffer(fh.read(self.geom_stride), dtype=np.float64, count=count)
        both = buf.reshape(2, n, 3)
        ref = both[0].copy()
        mm = both[1].copy()
        return ref, mm

    def _append_geoms(self, point: SamplePoint) -> Optional[int]:
        if not self.geom_stride:
            return None
        if point.geom_ref is None and point.geom_mm is None:
            return None
        if self._geoms is None:
            raise RuntimeError("store is closed; cannot append")
        n = int(self.natoms)
        block = np.full((2, n, 3), np.nan, dtype=np.float64)
        for i, geom in enumerate((point.geom_ref, point.geom_mm)):
            if geom is None:
                continue
            arr = np.asarray(geom, dtype=np.float64)
            if arr.shape != (n, 3):
                raise ValueError(
                    f"geometry for point {point.point_id} has shape {arr.shape}, "
                    f"expected ({n}, 3) from meta['natoms']"
                )
            block[i] = arr
        self._geoms.seek(0, os.SEEK_END)
        pos = self._geoms.tell()
        if pos % self.geom_stride:
            raise RuntimeError(
                f"{self.geoms_path} is {pos} bytes, not a multiple of the "
                f"{self.geom_stride}-byte record; reopen the store to repair it"
            )
        slot = pos // self.geom_stride
        self._geoms.write(block.tobytes(order="C"))
        self._geoms.flush()
        os.fsync(self._geoms.fileno())
        return int(slot)

    # ------------------------------------------------------------- appending

    def next_point_id(self) -> int:
        """The next free ``point_id`` (``max + 1``, so ids never collide)."""
        if not self._points:
            return 0
        return max(p.point_id for p in self._points) + 1

    def append(self, point: SamplePoint) -> SamplePoint:
        """Persist one point durably, then keep it in memory.

        The geometry record is written and ``fsync``-ed *before* the JSON
        line, so a crash can leave an orphan geometry record (harmless, dead
        space) but never a JSON line pointing at a record that is not there.
        """
        if self._jsonl is None:
            raise RuntimeError("store is closed; cannot append")
        if point.point_id in self._by_id:
            raise ValueError(
                f"point_id {point.point_id} already in the store; use next_point_id()"
            )
        slot = self._append_geoms(point)
        rec = self._point_to_record(point, slot)
        self._jsonl.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._jsonl.flush()
        os.fsync(self._jsonl.fileno())
        self._points.append(point)
        self._by_id[point.point_id] = point
        self._by_target.setdefault(self._target_key(point.target), point)
        return point

    def extend(self, points: Iterable[SamplePoint]) -> None:
        """Append several points, each durably."""
        for p in points:
            self.append(p)

    def update_meta(self, extra: Dict[str, Any]) -> None:
        """Merge ``extra`` into ``meta.json`` (atomic rewrite)."""
        self.meta.update(extra)
        _atomic_write_text(self.meta_path, json.dumps(_jsonable(self.meta), indent=2))

    # ---------------------------------------------------------------- access

    def __len__(self) -> int:
        return len(self._points)

    def __iter__(self):
        return iter(self._points)

    @property
    def points(self) -> List[SamplePoint]:
        """All stored points, failures included, ordered by ``point_id``."""
        return list(self._points)

    def ok_points(self) -> List[SamplePoint]:
        """Only the points that are usable in a fit (``ok=True``)."""
        return [p for p in self._points if p.ok]

    def failed_points(self) -> List[SamplePoint]:
        return [p for p in self._points if not p.ok]

    def targets(self) -> List[Tuple[float, ...]]:
        """Every target that has been *attempted* (so it is never retried)."""
        return [p.target for p in self._points]

    def failure_summary(self) -> Dict[str, int]:
        """Counts of failure reasons, for the honest failure report."""
        out: Dict[str, int] = {}
        for p in self._points:
            if p.ok:
                continue
            key = p.reason or "unspecified"
            out[key] = out.get(key, 0) + 1
        return out

    #: decimals used by the target index; a lookup at or below this
    #: tolerance is O(1), a looser one falls back to a linear scan.
    TARGET_INDEX_DECIMALS = 6

    @classmethod
    def _target_key(cls, target: Sequence[float]) -> tuple:
        arr = wrap_deg(np.asarray(target, dtype=float))
        return tuple(np.round(np.atleast_1d(arr), cls.TARGET_INDEX_DECIMALS))

    def find(self, target: Sequence[float], tol_deg: float = 1e-6) -> Optional[SamplePoint]:
        """Return the stored point at ``target`` (periodic match), if any.

        At the default tolerance this is an O(1) dictionary lookup on a
        rounded, canonically wrapped key -- which matters because resuming a
        5,832-node grid asks this question once per node.  A looser
        tolerance falls back to an explicit periodic scan.
        """
        want = wrap_deg(np.asarray(target, dtype=float))
        if tol_deg <= 10.0 ** (-self.TARGET_INDEX_DECIMALS):
            return self._by_target.get(self._target_key(want))
        for p in self._points:
            have = wrap_deg(np.asarray(p.target, dtype=float))
            if have.shape != want.shape:
                continue
            if float(np.max(np.abs(wrap_deg(have - want)))) <= tol_deg:
                return p
        return None

    def has_target(self, target: Sequence[float], tol_deg: float = 1e-6) -> bool:
        return self.find(target, tol_deg) is not None

    # ---------------------------------------------------------------- export

    def to_npz(
        self,
        path: str,
        include_geometries: bool = True,
        geometry_path: Optional[str] = None,
        geometry_dtype: str = "float32",
    ) -> Dict[str, str]:
        """Export the table to compressed NPZ (+ a companion geometry NPZ).

        Parameters
        ----------
        path
            Destination for the numbers: targets, both energies, the
            restraint diagnostic, achieved angles on both sides, the
            per-instance angles, ``ok``, the reasons, strategies and timings.
            ``meta.json`` is embedded as a JSON string so the file is
            self-describing.
        include_geometries
            Also write ``<stem>_geoms.npz`` (or ``geometry_path``) holding
            ``geom_ref``/``geom_mm`` stacks.  Split out because geometries
            dominate the size and are not needed for a refit of the energies.
        geometry_dtype
            ``float32`` (default) halves the geometry file; coordinates are
            only ever used as starting points or for angle measurement, where
            single precision is ample.

        Returns
        -------
        dict
            ``{"table": path, "geometries": path_or_None}``.
        """
        pts = self._points
        n = len(pts)
        d = len(pts[0].target) if n else int(self.meta.get("d", 0) or 0)

        def col(getter, fill=np.nan):
            out = np.full(n, fill, dtype=float)
            for i, p in enumerate(pts):
                v = getter(p)
                if v is not None:
                    out[i] = float(v)
            return out

        def vec(getter):
            out = np.full((n, d), np.nan, dtype=float)
            for i, p in enumerate(pts):
                v = getter(p)
                if v is not None:
                    out[i] = np.asarray(v, dtype=float)
            return out

        inst_keys = sorted(
            {int(k) for p in pts if p.angles_instances for k in p.angles_instances}
        )
        inst = np.full((n, len(inst_keys)), np.nan, dtype=float)
        for i, p in enumerate(pts):
            if not p.angles_instances:
                continue
            for j, k in enumerate(inst_keys):
                if int(k) in p.angles_instances:
                    inst[i, j] = float(p.angles_instances[int(k)])

        arrays = {
            "point_id": np.array([p.point_id for p in pts], dtype=np.int64),
            "target": vec(lambda p: p.target),
            "e_ref": col(lambda p: p.e_ref),
            "e_mm": col(lambda p: p.e_mm),
            "e_mm_restraint": col(lambda p: p.e_mm_restraint),
            "angles_ref": vec(lambda p: p.angles_ref),
            "angles_mm": vec(lambda p: p.angles_mm),
            "angles_instances": inst,
            "instance_keys": np.array(inst_keys, dtype=np.int64),
            "ok": np.array([bool(p.ok) for p in pts], dtype=bool),
            "reason": np.array([p.reason for p in pts], dtype=object),
            "strategy": np.array([p.strategy for p in pts], dtype=object),
            "wall_time": col(lambda p: p.wall_time, fill=0.0),
            "meta_json": np.array(json.dumps(_jsonable(self.meta)), dtype=object),
            "point_meta_json": np.array(
                json.dumps([_jsonable(p.meta or {}) for p in pts]), dtype=object
            ),
        }
        directory = os.path.dirname(os.path.abspath(path)) or "."
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(path, **arrays)

        geom_out = None
        if include_geometries and self.natoms:
            geom_out = geometry_path or (
                os.path.splitext(path)[0].replace(".npz", "") + "_geoms.npz"
            )
            na = int(self.natoms)
            gref = np.full((n, na, 3), np.nan, dtype=geometry_dtype)
            gmm = np.full((n, na, 3), np.nan, dtype=geometry_dtype)
            for i, p in enumerate(pts):
                if p.geom_ref is not None:
                    gref[i] = np.asarray(p.geom_ref, dtype=geometry_dtype)
                if p.geom_mm is not None:
                    gmm[i] = np.asarray(p.geom_mm, dtype=geometry_dtype)
            np.savez_compressed(
                geom_out,
                geom_ref=gref,
                geom_mm=gmm,
                point_id=arrays["point_id"],
                meta_json=arrays["meta_json"],
            )
        return {"table": path, "geometries": geom_out}


def load_npz(path: str, geometry_path: Optional[str] = None) -> Dict[str, Any]:
    """Read a :meth:`PointStore.to_npz` export.

    Returns a dict with the raw arrays, the decoded ``meta`` dict, and a
    ``points`` list of :class:`~parametrizani2.types.SamplePoint` so that a
    fit can be run straight off a published ground-truth grid.  Geometries
    are attached when the companion file is present.
    """
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data["meta_json"].item()))
    point_meta = json.loads(str(data.get("point_meta_json", np.array("[]")).item()))

    geoms = None
    if geometry_path is None:
        guess = os.path.splitext(path)[0].replace(".npz", "") + "_geoms.npz"
        geometry_path = guess if os.path.exists(guess) else None
    if geometry_path and os.path.exists(geometry_path):
        with np.load(geometry_path, allow_pickle=True) as z:
            geoms = {"geom_ref": z["geom_ref"], "geom_mm": z["geom_mm"]}

    inst_keys = [int(k) for k in np.atleast_1d(data.get("instance_keys", np.zeros(0)))]
    points: List[SamplePoint] = []
    n = int(data["point_id"].size)
    for i in range(n):
        inst = None
        if inst_keys and data["angles_instances"].size:
            row = data["angles_instances"][i]
            inst = {
                int(k): float(row[j])
                for j, k in enumerate(inst_keys)
                if np.isfinite(row[j])
            }
        def _maybe(arr_name, as_tuple=False):
            arr = data[arr_name][i]
            arr = np.atleast_1d(arr)
            if not np.all(np.isfinite(arr)):
                return None
            return tuple(float(x) for x in arr) if as_tuple else float(arr[0])

        points.append(
            SamplePoint(
                point_id=int(data["point_id"][i]),
                target=tuple(float(x) for x in np.atleast_1d(data["target"][i])),
                e_ref=_maybe("e_ref"),
                angles_ref=_maybe("angles_ref", as_tuple=True),
                geom_ref=(
                    None
                    if geoms is None
                    else np.asarray(geoms["geom_ref"][i], dtype=float)
                ),
                e_mm=_maybe("e_mm"),
                e_mm_restraint=_maybe("e_mm_restraint"),
                angles_mm=_maybe("angles_mm", as_tuple=True),
                geom_mm=(
                    None
                    if geoms is None
                    else np.asarray(geoms["geom_mm"][i], dtype=float)
                ),
                angles_instances=inst,
                ok=bool(data["ok"][i]),
                reason=str(data["reason"][i]),
                strategy=str(data["strategy"][i]),
                wall_time=float(data["wall_time"][i]),
                meta=dict(point_meta[i]) if i < len(point_meta) else {},
            )
        )
    return {"meta": meta, "points": points, "arrays": data, "geometries": geoms}
