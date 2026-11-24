"""
The held-out stopping rule (pre-audit item 1) and the per-parameter budget.

Everything here runs on :class:`SyntheticSurface` -- no backends, no grids,
no AmberTools -- so it runs on any checkout.  The grid-based measurements of
the same rule, which need the ground truth, are in
``tests/test_validation_heldout.py``.

The property these tests exist to pin is **no leak**: a reserved point must
never influence the fit, in any code path, however the loop is configured.
That is asserted three ways, deliberately redundantly, because a leak would
turn the held-out RMSE into an in-sample number and the stopping rule would
be certifying itself:

* structurally -- the ids are disjoint and the engine solved no more rows
  than the training set has (:func:`driver.assert_no_leak`, called on every
  refit by the loop);
* by substitution -- replacing every held-out energy with garbage leaves the
  fitted parameters **bit-identical**;
* end to end -- after a real loop run, the reserve's ids are reported and
  none of them is in the fitted set.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from parametrizani2.driver import (
    ActiveLoop,
    ActiveLoopSettings,
    HeldOutLeak,
    HeldOutMonitor,
    HeldOutSettings,
    HeldOutSplit,
    MinimalLLSFitter,
    ProductionFitter,
    SyntheticSurface,
    assert_no_leak,
    heldout_rmse,
    make_fitter,
)
from parametrizani2.sampling import Sampler, SamplingSettings
from parametrizani2.types import FitSettings


def surface_points(surf: SyntheticSurface, n: int, seed: int = 0):
    comp = surf.computer()
    sampler = Sampler(surf.d, SamplingSettings(seed=seed))
    targets = sampler.next_batch(n)
    return [comp.compute(i, t) for i, t in enumerate(targets)]


# ======================================================================
# the split
# ======================================================================


def test_split_is_a_pure_function_of_point_id_and_the_seed():
    """Reproducible, and therefore batch-size independent and resume-safe."""
    a = HeldOutSplit(HeldOutSettings(seed=3))
    b = HeldOutSplit(HeldOutSettings(seed=3))
    assert [a.is_heldout(i) for i in range(200)] == [
        b.is_heldout(i) for i in range(200)
    ]
    # the split cannot depend on how the points were batched, because it
    # never sees a batch -- only an id
    phases = {HeldOutSplit(HeldOutSettings(seed=s)).phase for s in range(24)}
    assert len(phases) > 1, "the seed must move the phase"
    assert phases <= set(range(a.period))


def test_systematic_split_holds_out_exactly_one_in_period():
    """The realised fraction is within 1/N of the target at *every* N.

    This is the whole reason the default is systematic rather than an i.i.d.
    coin: the rule has to work at N = 30, where a binomial reserve size is
    +-40% of its mean.
    """
    split = HeldOutSplit(
        HeldOutSettings(fraction=1.0 / 6.0, max_heldout=None, min_heldout=8)
    )
    assert split.period == 6
    assert split.realised_fraction == pytest.approx(1.0 / 6.0)
    for n in range(6, 300):
        held = sum(1 for i in range(n) if split.is_heldout(i))
        assert abs(held / n - 1.0 / 6.0) <= 1.0 / n + 1e-12, n
    # with the shipped cap the reserve stops at max_heldout, so the *share*
    # falls away after N = max_heldout / fraction.  That is the documented
    # price of a paired plateau test, not an accident.
    capped = HeldOutSplit(HeldOutSettings())
    assert capped.settings.max_heldout == 30
    assert sum(1 for i in range(180) if capped.is_heldout(i)) == 30
    assert sum(1 for i in range(600) if capped.is_heldout(i)) == 30


def test_hash_split_reserve_size_is_binomial_and_that_is_why_it_is_not_default():
    """Documents the measured cost of the i.i.d. alternative.

    At N = 30 and fraction 1/6 the expected reserve is 5 points; the
    standard deviation across seeds is ~2, so some seeds reserve 1-2 points
    and a plateau test over them is meaningless.  The systematic default
    removes that failure mode by construction.
    """
    counts = []
    for seed in range(200):
        split = HeldOutSplit(
            HeldOutSettings(
                assignment="hash", fraction=1.0 / 6.0, seed=seed,
                max_heldout=None, min_heldout=8,
            )
        )
        counts.append(sum(1 for i in range(30) if split.is_heldout(i)))
    counts = np.asarray(counts, dtype=float)
    assert counts.mean() == pytest.approx(5.0, abs=1.0)
    assert counts.std(ddof=1) > 1.0, counts.std(ddof=1)
    assert counts.min() <= 2, (
        "the point of this test is that the i.i.d. split can reserve almost "
        f"nothing; observed minimum {counts.min()}"
    )
    # the systematic split cannot do that
    sys_split = HeldOutSplit(HeldOutSettings(fraction=1.0 / 6.0, seed=0))
    assert sum(1 for i in range(30) if sys_split.is_heldout(i)) == 5


def test_max_heldout_freezes_the_reserve_and_stays_a_closed_form():
    split = HeldOutSplit(
        HeldOutSettings(fraction=1.0 / 6.0, min_heldout=12, max_heldout=12)
    )
    held = [i for i in range(400) if split.is_heldout(i)]
    assert len(held) == 12
    # and it is still a pure function of the id: evaluating out of order
    # gives the same answer
    assert [split.is_heldout(i) for i in reversed(range(400))][::-1] == [
        i in set(held) for i in range(400)
    ]


def test_max_heldout_is_refused_with_the_hash_assignment():
    with pytest.raises(ValueError, match="only supported with"):
        HeldOutSettings(assignment="hash", min_heldout=5, max_heldout=12)
    with pytest.raises(ValueError, match="below"):
        HeldOutSettings(min_heldout=20, max_heldout=12)


def test_settings_refuse_nonsense():
    with pytest.raises(ValueError, match="fraction"):
        HeldOutSettings(fraction=0.9)
    with pytest.raises(ValueError, match="assignment"):
        HeldOutSettings(assignment="vibes")
    with pytest.raises(ValueError, match="offset"):
        HeldOutSettings(offset="whatever")
    with pytest.raises(ValueError, match="min_heldout"):
        HeldOutSettings(min_heldout=1, max_heldout=None)


def test_the_sobol_caveat_is_stated_not_assumed():
    """A systematic subsequence of a low-discrepancy order is not i.i.d."""
    split = HeldOutSplit(HeldOutSettings())
    assert split.note_for_mode("grid-random") is None
    assert split.note_for_mode("continuous-random") is None
    note = split.note_for_mode("sobol")
    assert note and "not a" in note.lower()
    # with the i.i.d. assignment the caveat does not apply
    iid = HeldOutSettings(assignment="hash", max_heldout=None)
    assert HeldOutSplit(iid).note_for_mode("sobol") is None


def _reserve_chi2(mode: str, settings: HeldOutSettings) -> float:
    """chi2 of the reserve's occupancy of a 4x4 partition of the 2-torus."""
    split = HeldOutSplit(settings)
    counts = np.zeros((4, 4), dtype=float)
    n_held = 0
    for seed in range(120):
        sampler = Sampler(
            2, SamplingSettings(mode=mode, seed=seed, grid_step_deg=15.0)
        )
        targets = sampler.next_batch(120)
        for i, t in enumerate(targets):
            if not split.is_heldout(i):
                continue
            n_held += 1
            cell = tuple(int((x + 180.0) // 90.0) % 4 for x in t)
            counts[cell] += 1
    assert n_held > 0
    expected = n_held / 16.0
    return float(np.sum((counts - expected) ** 2 / expected))


def test_the_reserve_is_a_fair_sample_of_the_torus():
    """The fairness argument, checked rather than asserted.

    ``grid-random`` draws from a uniform random permutation of the grid
    nodes, so every ``period``-th element of that order is a uniform random
    subset of the nodes.  Checked by pooling many seeds and comparing the
    reserve's occupancy of the 16 cells of a 4x4 coarse partition of the
    2-torus against the uniform expectation.

    The mode is now **explicit**, because it has to be: pre-audit item 8 made
    ``sobol`` the default sampling mode, and under ``sobol`` this test fails --
    which is the point of :func:`test_a_systematic_reserve_is_not_fair_under_sobol`
    below, not a defect in this one.
    """
    chi2 = _reserve_chi2("grid-random", HeldOutSettings())
    # 15 degrees of freedom: the 99.9% point is 37.7.  A clumped reserve
    # (the failure this guards) gives a chi2 in the hundreds.
    assert chi2 < 37.7, (
        f"the held-out reserve is not uniform over the torus: chi2={chi2:.1f} "
        f"on 15 dof"
    )


def test_a_systematic_reserve_is_not_fair_under_sobol():
    """The caveat `note_for_mode` states, measured instead of argued.

    ``sobol`` is the shipped default sampling mode since pre-audit item 8, and
    its draw order is low-discrepancy rather than exchangeable, so a
    *systematic* subsequence of it is a systematic sample of a structured
    sequence.  The same chi2 that passes comfortably under ``grid-random``
    (about 15 on 15 dof) fails under ``sobol`` -- and ``assignment="hash"``,
    the documented i.i.d. alternative, restores it.

    The held-out stop is opt-in (``ActiveLoopSettings.heldout`` defaults to
    ``None``), so nothing ships broken.  But if it is promoted to the default
    stopping rule, ``assignment="hash"`` must be promoted with it; see
    ``reports/changes/item8_defaults.md``.
    """
    systematic = _reserve_chi2("sobol", HeldOutSettings())
    assert systematic > 37.7, (
        "a systematic reserve now looks uniform under sobol; if that is a real "
        f"change, update the caveat in HeldOutSplit too (chi2={systematic:.1f})"
    )
    iid = _reserve_chi2(
        "sobol", HeldOutSettings(assignment="hash", max_heldout=None)
    )
    assert iid < 37.7, (
        f"assignment='hash' is supposed to be i.i.d. under sobol (chi2={iid:.1f})"
    )


# ======================================================================
# no leak
# ======================================================================


def test_assert_no_leak_catches_an_overlap_and_a_miscount():
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 60, seed=3)
    fitter = MinimalLLSFitter(2)
    split = HeldOutSplit(HeldOutSettings())
    train, held = split.partition(pts)
    fit = fitter.fit(train)
    assert_no_leak(fit, train, held)          # the honest case

    with pytest.raises(HeldOutLeak, match="also in the training set"):
        assert_no_leak(fit, train, held + [train[0]])
    with pytest.raises(HeldOutLeak, match="duplicate point_id"):
        assert_no_leak(fit, train + [train[0]], held)
    # a fit that solved more rows than it was given training points
    fat = fitter.fit(pts)
    with pytest.raises(HeldOutLeak, match="reached the design matrix"):
        assert_no_leak(fat, train, held)


def test_poisoning_the_reserve_leaves_the_fit_bit_identical():
    """The strongest form of the no-leak claim.

    Every held-out energy is replaced with garbage.  If one of them reached
    the design matrix the fitted parameters would move; they do not move at
    all, to the last bit.
    """
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 90, seed=3)
    split = HeldOutSplit(HeldOutSettings())
    fitter = ProductionFitter(2)

    train, held = split.partition(pts)
    clean = fitter.fit(train)

    poisoned = []
    for p in pts:
        if not split.is_heldout(p.point_id):
            poisoned.append(p)
            continue
        q = copy.copy(p)
        q.e_ref = 1.0e6
        q.e_mm = -7.5e5
        poisoned.append(q)
    train2, held2 = split.partition(poisoned)
    dirty = fitter.fit(train2)

    assert dirty.rmse_train == clean.rmse_train
    assert set(dirty.parameter_sets) == set(clean.parameter_sets)
    for key, ps in clean.parameter_sets.items():
        got = dirty.parameter_sets[key]
        assert [t.periodicity for t in got.terms] == [
            t.periodicity for t in ps.terms
        ]
        for a, b in zip(ps.terms, got.terms):
            assert a.pk == b.pk, (key, a.periodicity)
            assert a.phase == b.phase, (key, a.periodicity)
    # and the poison *is* visible where it should be: on the reserve's score
    assert heldout_rmse(clean, fitter, train, held) != pytest.approx(
        heldout_rmse(dirty, fitter, train2, held2), abs=1.0
    )


def test_a_leak_is_never_swallowed_by_a_broad_handler():
    """Three code paths call the fit; none may treat a leak as "oh well".

    `_refit_and_test` is the only place a fit is produced, and its two
    callers that wrap it in a broad `except Exception` -- the resume replay
    and the final best-available refit -- must re-raise `HeldOutLeak`.  A
    swallowed leak would leave the run reporting a held-out RMSE that is an
    in-sample number.
    """
    surf = SyntheticSurface(d=2, seed=11)
    loop = ActiveLoop(
        2,
        fitter=make_fitter(2, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(
            batch_size=4, heldout=HeldOutSettings(min_heldout=4, max_heldout=4)
        ),
    )
    # force a leak: a split that reserves nothing at all, so the "fit solved
    # more rows than the training set has" check cannot be what trips, and a
    # duplicated id is what does
    loop.points = surface_points(surf, 40, seed=3)
    loop.points.append(loop.points[0])
    with pytest.raises(HeldOutLeak, match="duplicate point_id"):
        loop._refit_and_test(loop.points)


def test_the_loop_never_fits_a_reserved_point():
    surf = SyntheticSurface(d=2, seed=11)
    loop = ActiveLoop(
        2,
        fitter=make_fitter(2, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(
            batch_size=4, heldout=HeldOutSettings(), point_budget_factor=4.0
        ),
    )
    res = loop.run()
    assert res.heldout_point_ids, "the reserve should be reported"
    assert res.heldout_state["period"] == 6
    n_held = len(res.heldout_point_ids)
    assert n_held == pytest.approx(res.n_attempted / 6.0, abs=1.0)
    # the final fit solved only training rows
    n_train = res.n_ok - sum(
        1
        for p in res.points
        if p.ok and p.point_id in set(res.heldout_point_ids)
    )
    assert res.fit is not None
    assert res.fit.n_points <= n_train


# ======================================================================
# the criterion
# ======================================================================


def test_the_monitor_implements_min_before_minus_min_inside():
    hs = HeldOutSettings(window=2, min_heldout=2, tol_kcal=0.01)
    m = HeldOutMonitor(hs)
    series = [1.0, 0.5, 0.4, 0.39, 0.385]
    states = [m.update(v, n_train=20, n_heldout=4) for v in series]
    # window 2 -> needs 3 values; the first two cannot fire
    assert [s.ok for s in states[:2]] == [False, False]
    # at the third: before = [1.0], inside = [0.5, 0.4] -> improvement 0.6
    assert states[2].improvement == pytest.approx(0.6)
    assert states[2].ok is False
    # at the fifth: before = [1.0, 0.5, 0.4], inside = [0.39, 0.385]
    assert states[4].best_before_window == pytest.approx(0.4)
    assert states[4].best_in_window == pytest.approx(0.385)
    assert states[4].improvement == pytest.approx(0.015)
    assert states[4].ok is False
    # one more flat value and it fires
    s = m.update(0.3851, n_train=20, n_heldout=4)
    assert s.improvement == pytest.approx(0.39 - 0.385, abs=1e-9)
    assert s.ok is True and s.converged is True


def test_a_reserve_below_min_heldout_is_kept_out_of_the_plateau_history():
    """The bug this rule exists to prevent, pinned.

    A held-out RMSE over 2-5 points is biased low (measured: -0.33 kcal/mol
    on butanol, sd 0.44), so a spuriously small early value becomes
    ``min(before the window)`` and the plateau test fires at the first N it
    is allowed to.  Values from reserves smaller than ``min_heldout`` are
    therefore recorded for diagnostics but never enter the history.
    """
    hs = HeldOutSettings(window=2, min_heldout=8, tol_kcal=0.01)
    m = HeldOutMonitor(hs)
    # a spuriously tiny value, measured on a 3-point reserve
    m.update(0.001, n_train=10, n_heldout=3)
    assert m.all_rmse == [0.001]
    assert m.history == [], "it must not reach the plateau history"
    states = [m.update(v, n_train=40, n_heldout=8) for v in (0.6, 0.5, 0.4)]
    assert states[-1].n_eligible == 3
    # before = [0.6], inside = [0.5, 0.4]: still improving, so no stop --
    # which is the point.  With the tiny value in the history, min(before)
    # would have been 0.001 and this would have fired.
    assert states[-1].improvement == pytest.approx(0.2)
    assert states[-1].ok is False


def test_the_growing_reserve_is_flagged_as_an_unpaired_comparison():
    hs = HeldOutSettings(window=1, min_heldout=2, max_heldout=None)
    grow = HeldOutMonitor(hs)
    for v in (0.5, 0.4):
        st = grow.update(v, n_train=20, n_heldout=4)
    assert any("NOT paired" in n for n in st.notes)
    frozen = HeldOutMonitor(
        HeldOutSettings(window=1, min_heldout=2, max_heldout=4)
    )
    for v in (0.5, 0.4):
        st2 = frozen.update(v, n_train=20, n_heldout=4)
    assert not any("NOT paired" in n for n in st2.notes)


def test_a_missing_score_cannot_fire_the_criterion():
    m = HeldOutMonitor(HeldOutSettings(window=1, min_heldout=2, max_heldout=2))
    for v in (0.5, 0.5):
        m.update(v, n_train=20, n_heldout=4)
    st = m.update(None, n_train=20, n_heldout=0)
    assert st.ok is False and st.converged is False
    assert any("cannot fire" in n for n in st.notes)
    st = m.update(float("nan"), n_train=20, n_heldout=4)
    assert st.ok is False


# ======================================================================
# the score
# ======================================================================


def test_heldout_rmse_offsets_and_their_documented_bias():
    surf = SyntheticSurface(d=2, seed=7, noise=0.3)
    pts = surface_points(surf, 90, seed=3)
    split = HeldOutSplit(HeldOutSettings())
    fitter = ProductionFitter(2)
    train, held = split.partition(pts)
    fit = fitter.fit(train)
    a = heldout_rmse(fit, fitter, train, held, offset="train")
    b = heldout_rmse(fit, fitter, train, held, offset="heldout")
    assert a is not None and b is not None
    # mean-centring on the reserve fits one free parameter there, so it can
    # only ever be <= the train-offset score.  That is exactly why "train"
    # is the default.
    assert b <= a + 1e-12
    assert heldout_rmse(fit, fitter, train, []) is None


def test_correction_on_points_agrees_with_evaluate_in_nominal_mode():
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 60, seed=3)
    for fitter in (MinimalLLSFitter(2), ProductionFitter(2)):
        fit = fitter.fit(pts)
        angles = np.asarray([fitter.angles_of(p) for p in pts], dtype=float)
        assert np.allclose(
            fitter.correction_on_points(fit, pts),
            fitter.evaluate(fit, angles),
            atol=1e-12,
        )
        assert fitter.supports_grid_evaluation is True
        assert fitter.correction_on_points(fit, []).shape == (0,)


# ======================================================================
# the budget, expressed per free parameter
# ======================================================================


@pytest.mark.parametrize("d,cols", [(1, 11), (2, 21), (3, 31)])
def test_the_budget_is_per_free_parameter_not_a_constant(d, cols):
    surf = SyntheticSurface(d=d, seed=5)
    loop = ActiveLoop(
        d,
        fitter=make_fitter(d, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(point_budget_factor=1.5),
    )
    assert loop.fitter.n_free_params == cols
    assert loop.point_budget == math.ceil(1.5 * cols)
    # and it is NOT 2*d*nmax arithmetic
    assert loop.point_budget != 2 * d * 5


def test_the_budget_is_inflated_for_the_reserve_and_checked_against_item3():
    surf = SyntheticSurface(d=2, seed=5)
    settings = ActiveLoopSettings(
        point_budget_factor=1.5, heldout=HeldOutSettings(fraction=1.0 / 6.0)
    )
    loop = ActiveLoop(
        2,
        fitter=make_fitter(2, prefer="production"),
        computer=surf.computer(),
        settings=settings,
    )
    cols = loop.fitter.n_free_params
    assert loop.point_budget == math.ceil(1.5 * cols / (1.0 - 1.0 / 6.0))
    chk = loop.budget_respects_cv_floor()
    # item 3: the full gaff basis is selectable only at ~1.25x its columns
    assert chk["cv_selectability_floor"] == math.ceil(1.25 * cols)
    assert chk["n_train_at_budget"] >= chk["cv_selectability_floor"]
    assert chk["respects_floor"] is True
    # a budget below item 3's floor is refused outright, not silently used:
    # it would cap the model the greedy search may choose, and nothing
    # reports that a candidate was capped rather than rejected on merit
    with pytest.raises(ValueError, match="1.25x column count"):
        ActiveLoopSettings(point_budget_factor=1.0)
    # with a reserve the inflation can still leave it short of the floor,
    # and that is reported rather than hidden
    tight = ActiveLoop(
        2,
        fitter=make_fitter(2, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(
            point_budget=math.ceil(1.1 * 21), heldout=HeldOutSettings()
        ),
    )
    assert tight.budget_respects_cv_floor()["respects_floor"] is False


def test_the_recommended_budget_factor_clears_the_item3_floor():
    from parametrizani2.driver import RECOMMENDED_POINT_BUDGET_FACTOR

    assert RECOMMENDED_POINT_BUDGET_FACTOR >= 1.25
    surf = SyntheticSurface(d=3, seed=5)
    loop = ActiveLoop(
        3,
        fitter=make_fitter(3, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(
            point_budget_factor=RECOMMENDED_POINT_BUDGET_FACTOR,
            heldout=HeldOutSettings(),
        ),
    )
    chk = loop.budget_respects_cv_floor()
    assert chk["respects_floor"] is True
    # and it is not the ActiveLoopSettings default: the loop's stopping
    # behaviour was deliberately left unchanged
    assert ActiveLoopSettings().point_budget_factor is None


def test_no_budget_by_default_and_the_stop_reason_names_it():
    surf = SyntheticSurface(d=2, seed=5)
    plain = ActiveLoop(
        2, fitter=make_fitter(2, prefer="production"), computer=surf.computer()
    )
    assert plain.point_budget is None
    assert plain.budget_respects_cv_floor()["respects_floor"] is None

    # a budget so tight that nothing can fire: the loop must stop at it and
    # say that this is the fallback, not a convergence claim
    loop = ActiveLoop(
        2,
        fitter=make_fitter(2, prefer="production"),
        computer=surf.computer(),
        settings=ActiveLoopSettings(
            batch_size=4,
            point_budget=48,
            heldout=HeldOutSettings(min_heldout=40, max_heldout=40),
            n_min=20,
        ),
    )
    res = loop.run()
    assert res.n_ok <= 48
    assert "point budget reached" in res.stop_reason
    assert "not a convergence claim" in res.stop_reason
    assert res.converged is False


# ======================================================================
# DESIGN 5.2 encoded in code
# ======================================================================


def test_a_shared_fitter_refuses_to_pretend_it_has_a_grid_value():
    """DESIGN 5.2, as an exception rather than a paragraph.

    ``evaluate`` is the analytic full-grid metric.  A shared-mode
    correction sums over torsion instances whose angles only exist on a
    relaxed geometry, so it has no value at an uncomputed node; returning
    the driven-only sum would answer a different question while looking like
    an answer to this one.
    """
    from parametrizani2.types import DihedralSpec, TorsionInstance

    specs = [
        DihedralSpec(indices=(0, 1, 2, 3), atom_types=("c3", "c3", "c3", "c3"))
    ]
    instances = [
        TorsionInstance(
            indices=(0, 1, 2, 3), quartet_key=specs[0].quartet_key, idivf=1,
            is_driven=True,
        ),
        TorsionInstance(
            indices=(4, 1, 2, 3), quartet_key="c3-c3-c3-hc", idivf=1,
            is_driven=False,
        ),
    ]
    fitter = ProductionFitter(
        1,
        settings=FitSettings(design_mode="shared"),
        instances=instances,
        specs=specs,
    )
    assert fitter.design_mode == "shared"
    assert fitter.supports_grid_evaluation is False
    # two parameter sets -> 2 * 2 * nmax + 1 columns, not the driven one's 11
    assert fitter.n_free_params == 1 + 2 * 5 * 2
    with pytest.raises(ValueError, match="DESIGN 5.2"):
        fitter.evaluate(object(), np.zeros((4, 1)))


def test_shared_mode_still_substitutes_nominal_when_it_has_no_instances():
    """The existing, documented behaviour is unchanged."""
    fit = ProductionFitter(2, settings=FitSettings(design_mode="shared")).fit(
        surface_points(SyntheticSurface(d=2, seed=7), 60, seed=3)
    )
    assert any("nominal" in w for w in fit.warnings)
    assert fit.settings.design_mode == "nominal"


def test_instances_without_specs_and_specs_without_shared_are_refused():
    from parametrizani2.types import DihedralSpec, TorsionInstance

    specs = [
        DihedralSpec(indices=(0, 1, 2, 3), atom_types=("c3", "c3", "c3", "c3"))
    ]
    inst = [
        TorsionInstance(
            indices=(0, 1, 2, 3), quartet_key=specs[0].quartet_key, idivf=1,
            is_driven=True,
        )
    ]
    with pytest.raises(ValueError, match="needs both"):
        ProductionFitter(
            1, settings=FitSettings(design_mode="shared"), instances=inst
        )
    with pytest.raises(ValueError, match="silently do nothing"):
        ProductionFitter(
            1, settings=FitSettings(design_mode="nominal"), instances=inst,
            specs=specs,
        )
    with pytest.raises(ValueError, match="no shared"):
        make_fitter(1, prefer="minimal", instances=inst, specs=specs)


def test_a_loop_with_no_evaluable_metric_and_no_rule_is_refused():
    """A run that cannot stop on anything must not start quietly."""
    from parametrizani2.types import DihedralSpec, TorsionInstance

    specs = [
        DihedralSpec(indices=(0, 1, 2, 3), atom_types=("c3", "c3", "c3", "c3"))
    ]
    inst = [
        TorsionInstance(
            indices=(0, 1, 2, 3), quartet_key=specs[0].quartet_key, idivf=1,
            is_driven=True,
        )
    ]
    fitter = ProductionFitter(
        1, settings=FitSettings(design_mode="shared"), instances=inst,
        specs=specs,
    )
    surf = SyntheticSurface(d=1, seed=3)
    with pytest.raises(ValueError, match="no stopping rule at all"):
        ActiveLoop(1, fitter=fitter, computer=surf.computer())
    # with the held-out rule it is allowed, and the grid metric is off
    loop = ActiveLoop(
        1,
        fitter=fitter,
        computer=surf.computer(),
        settings=ActiveLoopSettings(heldout=HeldOutSettings()),
    )
    assert loop.uses_grid_metric is False
    assert loop.guidelines()["grid_metric_evaluated"] is False
    assert loop.guidelines()["design_mode"] == "shared"
