"""Tests for parametrizani2.sampling: reproducibility and no replacement."""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.sampling import (
    MODES,
    Sampler,
    SamplerExhausted,
    SamplingSettings,
    full_grid,
    grid_axis,
    snap_to_grid,
)
from parametrizani2.types import wrap_deg


# --------------------------------------------------------------------- grid


def test_grid_axis_is_canonical_half_open():
    axis = grid_axis(15.0)
    assert axis.size == 24
    assert axis[0] == -180.0
    assert axis[-1] == 165.0
    # every node is its own canonical wrap: +180 is never a node
    assert np.allclose(wrap_deg(axis), axis)


@pytest.mark.parametrize("step", [7.0, 11.0, 0.0, -15.0, 400.0])
def test_grid_axis_rejects_steps_that_do_not_close(step):
    with pytest.raises(ValueError):
        grid_axis(step)


def test_full_grid_shape_and_uniqueness():
    g = full_grid(3, 90.0)
    assert g.shape == (64, 3)
    assert len({tuple(row) for row in g}) == 64


def test_snap_to_grid_is_periodic():
    assert snap_to_grid([179.9], 15.0)[0] == -180.0
    assert snap_to_grid([-7.0], 15.0)[0] == 0.0
    assert snap_to_grid([180.0], 15.0)[0] == -180.0


# ---------------------------------------------------------- reproducibility


@pytest.mark.parametrize("mode", MODES)
def test_same_seed_same_sequence(mode):
    s1 = Sampler(2, SamplingSettings(mode=mode, seed=42))
    s2 = Sampler(2, SamplingSettings(mode=mode, seed=42))
    assert s1.next_batch(12) == s2.next_batch(12)


@pytest.mark.parametrize("mode", MODES)
def test_different_seed_different_sequence(mode):
    a = Sampler(2, SamplingSettings(mode=mode, seed=1)).next_batch(12)
    b = Sampler(2, SamplingSettings(mode=mode, seed=2)).next_batch(12)
    assert a != b


@pytest.mark.parametrize("mode", MODES)
def test_sequence_is_batch_size_independent(mode):
    """20 points as 5x4, as 2x10 and one at a time must all agree."""
    want = Sampler(2, SamplingSettings(mode=mode, seed=7)).next_batch(20)

    s = Sampler(2, SamplingSettings(mode=mode, seed=7))
    got_4 = []
    for _ in range(5):
        got_4 += s.next_batch(4)

    s = Sampler(2, SamplingSettings(mode=mode, seed=7))
    got_10 = s.next_batch(10) + s.next_batch(10)

    s = Sampler(2, SamplingSettings(mode=mode, seed=7))
    got_1 = [s.next_point() for _ in range(20)]

    assert got_4 == want
    assert got_10 == want
    assert got_1 == want


# ------------------------------------------------------- without replacement


@pytest.mark.parametrize("mode", ["grid-random", "sobol"])
def test_no_replacement_over_the_whole_grid(mode):
    """Draining a d=1, 24-node grid must give all 24 nodes exactly once."""
    s = Sampler(1, SamplingSettings(mode=mode, seed=3))
    drawn = []
    while not s.exhausted:
        batch = s.next_batch(5)
        if not batch:
            break
        drawn += batch
    assert len(drawn) == 24
    assert len(set(drawn)) == 24
    assert sorted(x[0] for x in drawn) == sorted(grid_axis(15.0).tolist())
    with pytest.raises(SamplerExhausted):
        s.next_batch(1)


@pytest.mark.parametrize("mode", ["grid-random", "sobol"])
def test_no_duplicates_in_a_long_run(mode):
    s = Sampler(2, SamplingSettings(mode=mode, seed=11))
    drawn = s.next_batch(300)
    assert len(drawn) == 300
    assert len(set(drawn)) == 300


def test_sobol_handles_duplicate_snaps_without_replacement():
    """Snapping Sobol' to a 24-node grid collides; collisions are dropped.

    24 is not a power of two, so the binary Sobol' strata do not line up with
    the grid cells and some points snap onto a node already taken.  The grid
    must still drain to exactly 24 unique nodes, and the number of discarded
    duplicates must be reported rather than hidden.
    """
    s = Sampler(1, SamplingSettings(mode="sobol", grid_step_deg=15.0, seed=0))
    drawn = []
    while not s.exhausted:
        batch = s.next_batch(1)
        if not batch:
            break
        drawn += batch
    assert len(drawn) == 24
    assert len(set(drawn)) == 24
    st = s.state()
    assert st["sobol_duplicates"] > 0
    assert st["sobol_consumed"] == len(drawn) + st["sobol_duplicates"]


def test_continuous_random_is_off_grid_and_in_range():
    s = Sampler(3, SamplingSettings(mode="continuous-random", seed=5))
    pts = np.array(s.next_batch(50))
    assert pts.shape == (50, 3)
    assert np.all(pts >= -180.0) and np.all(pts < 180.0)
    assert np.allclose(wrap_deg(pts), pts)
    # essentially surely not on the 15 deg grid
    assert not np.allclose(snap_to_grid(pts, 15.0), pts)
    assert s.remaining is None and not s.exhausted


# -------------------------------------------------------------- mark_used


def test_mark_used_prevents_redrawing():
    first = Sampler(2, SamplingSettings(seed=21)).next_batch(30)
    s = Sampler(2, SamplingSettings(seed=21))
    assert s.mark_used(first[:10]) == 10
    more = s.next_batch(20)
    assert set(more).isdisjoint(set(first[:10]))
    # continuing the same seeded stream: the remaining 20 of the original 30
    assert more == first[10:]


def test_mark_used_counts_off_grid_points_instead_of_ignoring_them():
    s = Sampler(2, SamplingSettings(seed=0))
    n = s.mark_used([(1.3, 2.7), (15.0, -30.0)])
    assert n == 1
    assert s.state()["offgrid_used"] == 1


def test_mark_used_rejects_wrong_dimension():
    s = Sampler(2, SamplingSettings(seed=0))
    with pytest.raises(ValueError):
        s.mark_used([(0.0, 0.0, 0.0)])


def test_state_is_json_friendly():
    import json

    s = Sampler(2, SamplingSettings(seed=0))
    s.next_batch(4)
    json.dumps(s.state())
    assert s.state()["n_drawn"] == 4
    assert s.state()["remaining"] == 576 - 4


def test_settings_validation():
    with pytest.raises(ValueError):
        SamplingSettings(mode="nope")
    with pytest.raises(ValueError):
        SamplingSettings(batch_size=0)
    with pytest.raises(ValueError):
        Sampler(0)
