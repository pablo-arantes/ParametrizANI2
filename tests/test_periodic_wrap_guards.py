"""Audit F: the two surviving mutants are both dropped periodic wraps.

Auditor F mutated 13 functions and 3 survived the whole suite. One was
`reference.energy_scale` (closed by `test_reference_units.py`). **The other
two are the same bug in two places -- a dropped periodic wrap:**

======= ======================================= ==============
mutant  function                                caught by
======= ======================================= ==============
M11     `conformers.angle_errors`                **0 tests**
M12     `store.PointStore._target_key`           **0 tests**
======= ======================================= ==============

That both survivors are periodic-wrap bugs says something about the suite on
its own. Periodicity is the central concept of a torsion package -- it is
what `wrap_deg`, the alias analysis and the seam checks all exist for -- and
the two places where a torsion angle is compared or bucketed had no test on
that property at all.

The two are *not* equally serious, and the difference only showed up when I
went looking for the call sites rather than trusting the symmetry:

**M11 is live and reachable.** Every grid in the project includes the
`-180.0` node: all producers step with the half-open
`np.arange(-180.0, 180.0, step)` (`benchmarks/conformer_bench/bench.py:56`,
`ring.py:366`, `probes.py:239,423`). The *achieved* angle is measured with
`np.degrees(np.arctan2(...))` (`topology.py:966`), whose range is
`(-180, 180]`. So a relaxed geometry that sits a hair on the plus side of
that node gives `achieved = +179.9`, `target = -180.0`. With the wrap that
is a 0.1 deg error; without it, 359.8. `max_angle_error` feeds three
acceptance gates -- `conformers.py:1338` (`gen_target_not_reached`),
`reference.py:954` (`ref_target_not_reached`) and `mm.py:924`
(`mm_target_not_reached`) -- so the mutation discards converged points at
the seam as failed optimizations. Silent data loss on one node of every
axis of every grid.

Why nothing caught it: there are **two** implementations of this function.
The benchmark twin in `benchmarks/conformer_bench/geometry.py` *is* pinned
at the seam -- `tests/test_conformer_bench.py:72` asserts
`max_angle_error((179.0,), (-179.0,)) == 2.0`. The shipped one in
`parametrizani2/conformers.py` had nothing. The suite tested the copy and
not the original.

**M12 is latent, not live** -- and saying otherwise would have been the
easy mistake here. With today's producers no unwrapped target ever reaches
the store: `driver.compute_target_list` wraps `tt` before asking
`store.has_target` (`driver.py:480-482`), and the half-open `arange` above
never emits `+180`. So the mutation changes no result that the project
currently computes. It is still worth a guard, because the contract it
breaks is the one `wrap_deg` is documented by -- "the two names of the same
grid node collapse onto one canonical value. This is what makes periodic
de-duplication ... well defined" -- and the moment a stored target is *not*
pre-wrapped (a hand-built `SamplePoint`, a store written by other code, a
proposal from the active loop) `--resume` silently recomputes the node and
`append` keeps both copies.

Note also *why* the existing wrapped-equivalence test
(`tests/test_store.py:106`, `has_target((-345.0, 330.0))`) cannot see the
mutation: `find` wraps the *query* before it builds the key, so the query
side is protected twice over. The unprotected side is the *stored* key,
built in `append` (`store.py:578`) and in `_load_points` (`store.py:421`)
from `point.target` exactly as given. The seam is the only place where
wrapping the query is not enough -- stored `+180` keys as `+180`, while
every lookup keys as `-180`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


# --------------------------------------------------------------------------
# M11 -- conformers.angle_errors (live bug)
# --------------------------------------------------------------------------


def test_angle_errors_measures_distance_on_the_circle():
    """The seam is the whole point: -180 and +180 are the same angle.

    Without the wrap each seam case reads as its 360-complement, and the
    acceptance gates reject a converged point.
    """
    from parametrizani2.conformers import angle_errors

    cases = [
        # (achieved, target, expected error)
        (-179.9, 180.0, 0.1),
        (180.0, -179.9, 0.1),
        (179.9, -180.0, 0.1),   # the reachable case: node -180, arctan2 range
        (179.5, -179.5, 1.0),
        (-179.5, 179.5, 1.0),
        (0.0, 0.0, 0.0),
        (90.0, 85.0, 5.0),
        (-90.0, -85.0, 5.0),
        # the largest possible circular distance is 180, never more
        (0.0, 180.0, 180.0),
        (-180.0, 0.0, 180.0),
    ]
    for achieved, target, expected in cases:
        got = float(angle_errors([achieved], [target])[0])
        assert got == pytest.approx(expected, abs=1e-9), (achieved, target)


def test_no_circular_error_can_exceed_180_degrees():
    """The property that makes the wrap necessary, over the whole circle.

    A dropped wrap shows up here immediately: differences approach 360.
    """
    from parametrizani2.conformers import angle_errors

    grid = np.arange(-180.0, 180.0, 7.5)
    achieved, target = np.meshgrid(grid, grid)
    errors = angle_errors(achieved.ravel(), target.ravel())
    assert errors.size == grid.size ** 2
    assert float(errors.max()) <= 180.0 + 1e-9, (
        f"largest circular error {errors.max():.3f} exceeds 180 deg, so the "
        "periodic wrap is missing"
    )
    assert float(errors.min()) >= 0.0


def test_a_converged_point_at_the_minus_180_node_is_not_called_a_failure():
    """The live consequence, stated as the acceptance gates state it.

    Every grid has a -180.0 node (`arange(-180, 180, step)`) and the
    measured angle comes from `arctan2`, range (-180, 180].  A geometry a
    hair on the plus side of that node is converged; the gates compare
    `max_angle_error` against `angle_tol_deg`, typically a few degrees.
    """
    from parametrizani2.conformers import max_angle_error

    tol_deg = 5.0  # the order of the shipped angle_tol_deg
    for achieved in (179.99, 180.0, -179.99, 177.0, -177.0):
        err = max_angle_error([achieved, 0.0], [-180.0, 0.0])
        assert err <= tol_deg, (
            f"an achieved angle of {achieved} at the -180 node reads as a "
            f"{err:.2f} deg error, so the point is discarded as "
            "gen_/ref_/mm_target_not_reached"
        )
    # and the tolerance still rejects what it should
    assert max_angle_error([-170.0, 0.0], [-180.0, 0.0]) == pytest.approx(10.0)
    # NaN still propagates, which is the documented behaviour
    assert np.isnan(max_angle_error([float("nan")], [0.0]))


def test_angle_errors_is_symmetric():
    """|a - b| on the circle cannot depend on the order."""
    from parametrizani2.conformers import angle_errors

    rng = np.random.default_rng(20261130)
    a = rng.uniform(-180.0, 180.0, size=200)
    b = rng.uniform(-180.0, 180.0, size=200)
    assert np.allclose(angle_errors(a, b), angle_errors(b, a))


def test_the_shipped_function_matches_its_tested_benchmark_twin():
    """Why M11 survived: two implementations, only the copy was pinned.

    `tests/test_conformer_bench.py:72` pins the benchmark twin at the seam.
    Nothing pinned the shipped one.  Keeping them equal is what stops the
    tested copy from drifting away from the one that ships.
    """
    from benchmarks.conformer_bench.geometry import (
        max_angle_error as bench_max_angle_error,
    )
    from parametrizani2.conformers import max_angle_error

    rng = np.random.default_rng(7)
    for _ in range(50):
        a = rng.uniform(-200.0, 200.0, size=3)
        t = rng.uniform(-200.0, 200.0, size=3)
        assert max_angle_error(a, t) == pytest.approx(
            bench_max_angle_error(tuple(a), tuple(t)), abs=1e-9
        )
    # including the seam case the benchmark twin is pinned on
    assert max_angle_error([179.0], [-179.0]) == pytest.approx(2.0)


# --------------------------------------------------------------------------
# M12 -- store.PointStore._target_key (latent; a contract guard)
# --------------------------------------------------------------------------


def test_the_dedup_key_identifies_the_seam():
    """+180 and -180 must key alike, or the two names of one node diverge.

    This is the contract in `wrap_deg`'s own docstring.  It is latent today
    because every stored target is pre-wrapped -- see the module docstring.
    """
    from parametrizani2.store import PointStore

    key = PointStore._target_key
    assert key([-180.0]) == key([180.0])
    assert key([-180.0, 0.0]) == key([180.0, 0.0])
    assert key([180.0, -180.0]) == key([-180.0, 180.0])
    # a full turn is the same angle too
    assert key([0.0]) == key([360.0])
    assert key([90.0]) == key([-270.0])
    # and genuinely different angles stay different
    assert key([90.0]) != key([-90.0])
    assert key([0.0]) != key([180.0])


def test_the_dedup_key_is_stable_over_the_whole_circle():
    """Every angle and its +-360 images share one key.

    A dropped wrap fails on the first shifted value; the rounding that
    remains in the mutant would not.
    """
    from parametrizani2.store import PointStore

    key = PointStore._target_key
    for base in np.arange(-180.0, 180.0, 11.25):
        assert key([base]) == key([base + 360.0]), base
        assert key([base]) == key([base - 360.0]), base


def test_a_point_stored_unwrapped_is_still_found_by_its_canonical_name(tmp_path):
    """The unprotected side: the key `append` builds from `point.target`.

    `find` wraps the query, so only the *stored* spelling is at risk.  A
    store written with the +180 spelling must still answer the de-dup
    question `driver.compute_target_list` asks, which it asks with the wrapped
    -180.
    """
    from parametrizani2.store import PointStore
    from parametrizani2.types import SamplePoint

    store = PointStore.create(str(tmp_path / "store"))
    try:
        store.append(SamplePoint(point_id=0, target=(180.0, 0.0), ok=True))
        for spelling in ((-180.0, 0.0), (180.0, 0.0), (180.0, 360.0)):
            found = store.find(spelling)
            assert found is not None, (
                f"a point stored at (180.0, 0.0) was not found at {spelling}; "
                "the de-dup index is not periodic, so --resume recomputes it"
            )
            assert found.point_id == 0
            assert store.has_target(spelling)
    finally:
        store.close()


def test_the_seam_survives_a_reopen(tmp_path):
    """`_load_points` rebuilds the index from disk, so it needs the guard too.

    Resuming is the whole reason the index exists; it is rebuilt at
    `store.py:421`, a second call site of the same key.
    """
    from parametrizani2.store import PointStore
    from parametrizani2.types import SamplePoint

    root = str(tmp_path / "store")
    store = PointStore.create(root)
    try:
        store.append(SamplePoint(point_id=0, target=(180.0,), ok=True))
    finally:
        store.close()

    reopened = PointStore.open(root)
    try:
        assert len(reopened) == 1
        assert reopened.has_target((-180.0,)), (
            "after a reopen the seam point is invisible to --resume"
        )
        assert reopened.find((-180.0,)).point_id == 0
    finally:
        reopened.close()


# --------------------------------------------------------------------------
# the statement about the suite
# --------------------------------------------------------------------------


def test_wrap_deg_is_the_one_definition_both_rely_on():
    """Both call sites must use the shared helper, not a local re-derivation.

    Two definitions of "the same angle" is how the shipped `angle_errors`
    drifted out of test coverage while its benchmark twin stayed pinned.
    """
    import inspect

    from parametrizani2 import conformers, store

    assert "wrap_deg" in inspect.getsource(conformers.angle_errors)
    assert "wrap_deg" in inspect.getsource(store.PointStore._target_key)
    # and the helper itself maps the circle into [-180, 180)
    from parametrizani2.types import wrap_deg

    assert float(wrap_deg(np.asarray([180.0]))[0]) == pytest.approx(-180.0)
    assert float(wrap_deg(np.asarray([-180.0]))[0]) == pytest.approx(-180.0)
    assert float(wrap_deg(np.asarray([360.0]))[0]) == pytest.approx(0.0)
