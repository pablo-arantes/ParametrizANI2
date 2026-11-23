"""Tests for parametrizani2.store: durability, resume, crash recovery."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from parametrizani2.store import GEOMS_NAME, POINTS_NAME, PointStore, load_npz
from parametrizani2.types import SamplePoint

NATOMS = 4


def make_point(pid: int, target=(0.0, 0.0), ok: bool = True) -> SamplePoint:
    rng = np.random.default_rng(pid)
    return SamplePoint(
        point_id=pid,
        target=tuple(float(x) for x in target),
        e_ref=-1234.5 + pid,
        angles_ref=tuple(float(x) + 0.1 for x in target),
        geom_ref=rng.normal(size=(NATOMS, 3)),
        e_mm=2.5 + 0.1 * pid,
        e_mm_restraint=0.001 * pid,
        angles_mm=tuple(float(x) - 0.2 for x in target),
        geom_mm=rng.normal(size=(NATOMS, 3)),
        angles_instances={0: 12.0, 1: -34.0, 7: 56.0},
        ok=ok,
        reason="" if ok else "reference:synthetic non-convergence",
        strategy="unit-test",
        wall_time=0.25,
        meta={"backend": "test", "steps": 7},
    )


def base_meta():
    return {"d": 2, "molecule": "unit-test", "dihedrals": [[0, 1, 2, 3], [1, 2, 3, 4]]}


@pytest.fixture()
def store(tmp_path):
    s = PointStore.create(
        str(tmp_path / "run"), meta=base_meta(), natoms=NATOMS
    )
    yield s
    s.close()


# ------------------------------------------------------------- round trip


def test_round_trip_preserves_every_field(tmp_path):
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        original = make_point(0, (15.0, -30.0))
        s.append(original)

    with PointStore.open(root) as s2:
        assert len(s2) == 1
        p = s2.points[0]
        assert p.point_id == original.point_id
        assert p.target == original.target
        assert p.e_ref == original.e_ref
        assert p.e_mm == original.e_mm
        assert p.e_mm_restraint == original.e_mm_restraint
        assert p.angles_ref == original.angles_ref
        assert p.angles_mm == original.angles_mm
        assert p.angles_instances == original.angles_instances
        assert p.ok is True
        assert p.strategy == "unit-test"
        assert p.wall_time == pytest.approx(0.25)
        assert p.meta["backend"] == "test"
        assert np.allclose(p.geom_ref, original.geom_ref)
        assert np.allclose(p.geom_mm, original.geom_mm)
        assert s2.recovery.clean


def test_failures_are_kept_and_summarised(store):
    store.append(make_point(0, (0.0, 0.0), ok=True))
    store.append(make_point(1, (15.0, 0.0), ok=False))
    store.append(make_point(2, (30.0, 0.0), ok=False))
    assert len(store) == 3
    assert len(store.ok_points()) == 1
    assert len(store.failed_points()) == 2
    assert store.failure_summary() == {
        "reference:synthetic non-convergence": 2
    }
    # a failure is still an attempted target: it is never silently retried
    assert len(store.targets()) == 3


def test_duplicate_point_id_is_refused(store):
    store.append(make_point(0))
    with pytest.raises(ValueError, match="already in the store"):
        store.append(make_point(0))


def test_next_point_id_and_find(store):
    assert store.next_point_id() == 0
    store.append(make_point(0, (15.0, -30.0)))
    store.append(make_point(1, (45.0, 60.0)))
    assert store.next_point_id() == 2
    assert store.has_target((15.0, -30.0))
    assert store.has_target((-345.0, 330.0))  # same point, wrapped
    assert not store.has_target((15.0, -31.0))
    assert store.find((45.0, 60.0)).point_id == 1


def test_find_uses_the_index_and_still_honours_a_loose_tolerance(store):
    store.append(make_point(0, (15.0, -30.0)))
    # exact / wrapped lookups go through the O(1) index
    assert store.find((15.0, -30.0)).point_id == 0
    assert store.find((375.0, 330.0)).point_id == 0
    assert store.find((15.5, -30.0)) is None
    # a deliberately loose tolerance falls back to a periodic scan
    assert store.find((15.4, -30.2), tol_deg=1.0).point_id == 0
    assert store.find((20.0, -30.0), tol_deg=1.0) is None


def test_geometry_shape_is_validated(store):
    bad = make_point(0)
    bad.geom_ref = np.zeros((NATOMS + 1, 3))
    with pytest.raises(ValueError, match="expected"):
        store.append(bad)


# ----------------------------------------------------------------- resume


def test_resume_sees_everything_and_continues_ids(tmp_path):
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        for i in range(5):
            s.append(make_point(i, (15.0 * i, 0.0), ok=(i % 2 == 0)))
    with PointStore.open(root) as s2:
        assert len(s2) == 5
        assert s2.next_point_id() == 5
        s2.append(make_point(5, (90.0, 0.0)))
    with PointStore.open(root) as s3:
        assert len(s3) == 6
        assert [p.point_id for p in s3.points] == list(range(6))


def test_open_or_create_refuses_an_incompatible_store(tmp_path):
    root = str(tmp_path / "run")
    PointStore.create(root, meta=base_meta(), natoms=NATOMS).close()
    other = dict(base_meta())
    other["molecule"] = "something-else"
    with pytest.raises(ValueError, match="incompatible"):
        PointStore.open_or_create(root, meta=other, natoms=NATOMS)


def test_create_refuses_to_clobber(tmp_path):
    root = str(tmp_path / "run")
    PointStore.create(root, meta=base_meta(), natoms=NATOMS).close()
    with pytest.raises(FileExistsError):
        PointStore.create(root, meta=base_meta(), natoms=NATOMS)
    PointStore.create(root, meta=base_meta(), natoms=NATOMS, overwrite=True).close()


def test_refit_without_geometries_is_cheap(tmp_path):
    """A refit only needs the numbers; geometries can stay on disk."""
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        for i in range(3):
            s.append(make_point(i, (15.0 * i, 0.0)))
    with PointStore.open(root, load_geometries=False) as s2:
        assert len(s2) == 3
        assert all(p.geom_ref is None and p.geom_mm is None for p in s2.points)
        # but the quantities a fit needs are all there
        assert all(p.e_ref is not None and p.e_mm is not None for p in s2.points)
        assert all(p.angles_mm is not None for p in s2.points)


# -------------------------------------------------------- crash recovery


def test_resume_after_simulated_crash_mid_write(tmp_path):
    """Truncate the JSON tail and the geometry tail, as a kill -9 would."""
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        for i in range(6):
            s.append(make_point(i, (15.0 * i, 0.0)))

    points_path = os.path.join(root, POINTS_NAME)
    geoms_path = os.path.join(root, GEOMS_NAME)
    with open(points_path, "r+b") as fh:
        data = fh.read()
        fh.seek(0)
        fh.truncate()
        fh.write(data[: -len(data.split(b"\n")[-2]) // 2])  # half of the last line
    with open(geoms_path, "r+b") as fh:
        fh.truncate(os.path.getsize(geoms_path) - 17)       # torn record

    with PointStore.open(root) as s2:
        assert not s2.recovery.clean
        assert s2.recovery.truncated_json_lines == 1
        assert s2.recovery.truncated_geometry_bytes > 0
        # the surviving points are intact and keep their ids
        assert len(s2) == 5
        assert [p.point_id for p in s2.points] == [0, 1, 2, 3, 4]
        assert all(p.e_ref is not None for p in s2.points)
        # and the store is immediately usable again
        assert s2.next_point_id() == 5
        s2.append(make_point(5, (300.0, 0.0)))
    with PointStore.open(root) as s3:
        assert len(s3) == 6
        assert s3.recovery.clean


def test_lost_geometry_record_is_reported_not_guessed(tmp_path):
    """A point whose coordinates were lost keeps its energies and is counted."""
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        for i in range(3):
            s.append(make_point(i, (15.0 * i, 0.0)))
    geoms_path = os.path.join(root, GEOMS_NAME)
    stride = 2 * NATOMS * 3 * 8
    with open(geoms_path, "r+b") as fh:
        fh.truncate(stride)  # keep only point 0's coordinates

    with PointStore.open(root) as s2:
        assert len(s2) == 3
        assert s2.recovery.points_missing_geometry == 2
        assert s2.points[0].geom_ref is not None
        assert s2.points[1].geom_ref is None
        assert s2.points[2].geom_ref is None
        assert s2.points[2].e_ref is not None  # the expensive part survived


def test_unparsable_line_is_dropped_and_counted(tmp_path):
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        s.append(make_point(0))
        s.append(make_point(1, (15.0, 0.0)))
    with open(os.path.join(root, POINTS_NAME), "a") as fh:
        fh.write("{this is not json}\n")
    with PointStore.open(root) as s2:
        assert len(s2) == 2
        assert s2.recovery.unparsable_json_lines == 1


def test_meta_is_atomic_and_updatable(tmp_path):
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        s.update_meta({"generation_stats": {"n_ok": 3}})
        assert json.load(open(s.meta_path))["generation_stats"]["n_ok"] == 3
        assert json.load(open(s.meta_path))["natoms"] == NATOMS
    # no temp files left behind
    assert not [f for f in os.listdir(root) if f.startswith(".tmp-")]


# ----------------------------------------------------------------- export


def test_npz_round_trip(tmp_path):
    root = str(tmp_path / "run")
    with PointStore.create(root, meta=base_meta(), natoms=NATOMS) as s:
        for i in range(4):
            s.append(make_point(i, (15.0 * i, -30.0), ok=(i != 2)))
        out = s.to_npz(str(tmp_path / "export.npz"))
    assert os.path.exists(out["table"])
    assert os.path.exists(out["geometries"])

    loaded = load_npz(out["table"])
    assert loaded["meta"]["molecule"] == "unit-test"
    assert len(loaded["points"]) == 4
    assert [p.ok for p in loaded["points"]] == [True, True, False, True]
    assert loaded["points"][0].angles_instances == {0: 12.0, 1: -34.0, 7: 56.0}
    assert loaded["points"][0].meta["backend"] == "test"
    assert loaded["points"][1].e_ref == pytest.approx(-1233.5)
    # float32 geometries: close, not bit-identical
    assert np.allclose(
        loaded["points"][0].geom_ref, make_point(0).geom_ref, atol=1e-6
    )


def test_store_without_geometry_support(tmp_path):
    """natoms=None disables geometry storage but keeps everything else."""
    root = str(tmp_path / "run")
    with PointStore.create(root, meta={"d": 2}, natoms=None) as s:
        assert s.geom_stride == 0
        s.append(make_point(0))
    with PointStore.open(root) as s2:
        assert len(s2) == 1
        assert s2.points[0].geom_ref is None
        assert s2.points[0].e_ref is not None
        assert not os.path.exists(os.path.join(root, GEOMS_NAME))
