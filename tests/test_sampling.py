"""Tests for parametrizani2.sampling: reproducibility and no replacement."""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.sampling import (
    MODES,
    Sampler,
    SamplerExhausted,
    SamplingSettings,
    alias_report,
    check_identifiable,
    coarsest_alias_free_step,
    full_grid,
    grid_axis,
    snap_to_grid,
)
from parametrizani2.types import wrap_deg

GAFF = (1, 2, 3, 4, 6)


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


# --------------------------------------------------- basis identifiability
#
# The grid step decides which periodicities are identifiable at all,
# independently of the basis (derived and measured by Agent B). These tests
# pin the arithmetic rule against the ranks Agent B measured with the real
# engine: see also tests/test_driver.py for the empirical cross-check.


@pytest.mark.parametrize("step", [5.0, 10.0, 12.0, 15.0, 18.0, 20.0, 24.0])
def test_fine_steps_support_the_whole_gaff_basis(step):
    r = alias_report(step, GAFF)
    assert r.clean
    assert r.lost_columns_per_set == 0
    assert "supports every periodicity" in r.message()


def test_the_package_default_step_is_alias_free():
    assert alias_report(SamplingSettings().grid_step_deg, GAFF).clean


def test_the_ground_truth_3d_step_is_alias_free():
    """The d=3 ground-truth grid is at 20 deg; it must support the basis."""
    assert alias_report(20.0, GAFF).clean


def test_30_deg_loses_exactly_the_n6_phase():
    r = alias_report(30.0, GAFF)
    assert not r.clean
    assert r.sin_vanishes == (6,)
    assert r.cos_is_constant == ()
    assert r.collinear_pairs == ()
    assert r.lost_columns_per_set == 1
    assert "sin(6*phi) is 0 at every node" in r.message()


def test_60_deg_collapses_the_basis_to_five_columns_per_set():
    r = alias_report(60.0, GAFF)
    assert set(r.sin_vanishes) == {3, 6}
    assert set(r.cos_is_constant) == {6}
    assert (2, 4, "sum") in r.collinear_pairs
    # 10 cos/sin columns per set, 5 of them dependent -> 1 + 5d identifiable
    assert r.lost_columns_per_set == 5


def test_coarsest_alias_free_step_depends_on_the_basis():
    assert coarsest_alias_free_step(GAFF) == 24.0
    assert coarsest_alias_free_step((1, 2, 3, 4, 5)) == 30.0
    assert coarsest_alias_free_step((1, 2, 3)) == 45.0


def test_an_aliasing_step_warns_by_default_and_can_raise():
    with pytest.raises(ValueError, match="ALIASES"):
        check_identifiable(30.0, GAFF, on_alias="raise")
    # the default is a loud warning, never silence
    report = check_identifiable(30.0, GAFF, on_alias="warn")
    assert not report.clean
    with pytest.raises(ValueError, match="never ignored silently"):
        check_identifiable(30.0, GAFF, on_alias="ignore")


def test_the_sampler_itself_refuses_a_bad_step_when_asked(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        Sampler(2, SamplingSettings(grid_step_deg=30.0))
    assert any("ALIASES the basis" in r.message for r in caplog.records)
    with pytest.raises(ValueError, match="ALIASES"):
        Sampler(2, SamplingSettings(grid_step_deg=30.0, on_alias="raise"))
    # a basis without n=6 is fine at 30 deg
    assert Sampler(
        2, SamplingSettings(grid_step_deg=30.0, basis_periodicities=(1, 2, 3, 4))
    ).n_nodes == 144


def test_continuous_random_is_never_checked_for_aliasing():
    """There is no grid, so there is nothing to alias."""
    s = Sampler(
        2, SamplingSettings(mode="continuous-random", grid_step_deg=60.0)
    )
    assert s.n_nodes == 0
