"""
Tests for parametrizani2.driver.

The convergence criteria are tested on a *scripted* fitter, where the
sequence of fitted corrections and CV RMSEs is prescribed, so the iteration
at which the loop must declare convergence is known exactly.  The fitter and
the loop are tested on :class:`SyntheticSurface`, where the planted Fourier
coefficients are the known answer.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest

from parametrizani2.driver import (
    ActiveLoop,
    ActiveLoopSettings,
    ConvergenceMonitor,
    ConvergenceSettings,
    MinimalLLSFitter,
    PointComputer,
    ProductionFitter,
    SyntheticSurface,
    compute_points,
    compute_target_list,
    evaluate_correction_on_angles,
    make_fitter,
    synthetic_computer_factory,
)
from parametrizani2.sampling import Sampler, SamplingSettings, alias_report, full_grid
from parametrizani2.store import PointStore
from parametrizani2.types import FitResult, FitSettings, FitTerm, ParameterSet


# ======================================================================
# a fitter whose output sequence is prescribed
# ======================================================================


class ScriptedFitter:
    """Returns a prescribed sequence of ``(amplitude, cv_rmse)`` fits.

    The correction is ``amplitude * (1 + cos(phi_1))``, so two fits with the
    same amplitude have *identical* corrections and the measured change is
    exactly zero.
    """

    def __init__(self, script: Sequence[Tuple[float, Optional[float]]]) -> None:
        self.script = list(script)
        self.calls = 0
        self.quartet_keys = ["phi1"]

    @property
    def n_free_params(self) -> int:
        return 1

    def fit(self, points) -> FitResult:
        amp, cv = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        ps = ParameterSet(
            quartet_key="phi1",
            atom_types=None,
            terms=[FitTerm(periodicity=1, pk=float(amp), phase=0.0)],
        )
        return FitResult(
            parameter_sets={"phi1": ps},
            constant=100.0 * self.calls,  # must not affect the criterion
            rmse_train=0.1,
            rmse_cv=cv,
            n_points=len(points),
            n_params=1,
        )

    def evaluate(self, fit: FitResult, angles_deg: np.ndarray) -> np.ndarray:
        return evaluate_correction_on_angles(fit, self.quartet_keys, angles_deg)


def run_script(script, **kw) -> List:
    monitor = ConvergenceMonitor(1, ConvergenceSettings(**kw))
    fitter = ScriptedFitter(script)
    states = []
    for i in range(len(script)):
        states.append(monitor.update(fitter.fit([None] * (10 + i)), fitter, 10 + i))
    return states, monitor


# ------------------------------------------------- criterion 1: correction


def test_correction_criterion_fires_exactly_when_the_window_fills():
    # amplitude jumps once, then never changes again
    script = [(0.0, 1.0), (1.0, 1.0)] + [(1.0, 1.0)] * 5
    states, monitor = run_script(script, window=5, tol_kcal=0.05)
    changes = [s.corr_change for s in states]
    assert changes[0] is None
    # pk*(1 + cos) mean-centred is pk*cos, so a jump of 1.0 in pk is a
    # maximum change of 1.0 kcal/mol on the grid
    assert changes[1] == pytest.approx(1.0)
    assert all(c == pytest.approx(0.0) for c in changes[2:])
    ok = [s.corr_ok for s in states]
    # need 5 consecutive small changes: available only from the 7th fit
    assert ok == [False, False, False, False, False, False, True]
    assert [s.converged for s in states] == [False] * 6 + [True]


def test_correction_criterion_ignores_the_global_constant():
    """The fitted energy offset is not physics and must not block or trigger."""
    states, monitor = run_script([(1.0, 0.5)] * 7, window=5)
    assert all(
        s.corr_change == pytest.approx(0.0) for s in states if s.corr_change is not None
    )
    # and the stored correction surfaces are mean-centred
    for corr in monitor.corr_history:
        assert float(np.mean(corr)) == pytest.approx(0.0, abs=1e-12)


def test_correction_criterion_does_not_fire_while_the_fit_still_moves():
    script = [(float(i) * 0.1, 1.0) for i in range(12)]
    states, _ = run_script(script, window=5, tol_kcal=0.05)
    assert all(s.corr_change == pytest.approx(0.1) for s in states[1:])
    assert not any(s.converged for s in states)


def test_tolerance_is_respected_exactly():
    # a steady change of 0.04 kcal/mol per refit is below the 0.05 default
    script = [(0.04 * i, 1.0) for i in range(8)]
    states, _ = run_script(script, window=5, tol_kcal=0.05)
    assert states[-1].corr_change == pytest.approx(0.04)
    assert states[-1].corr_ok is True
    # the same sequence against a 0.03 tolerance must not converge
    states, _ = run_script(script, window=5, tol_kcal=0.03)
    assert all(s.corr_ok is False for s in states)
    assert not any(s.converged for s in states)


# -------------------------------------------------------- criterion 2: CV


def test_cv_criterion_blocks_while_cv_keeps_improving():
    """Correction frozen, CV still falling: NOT converged."""
    cvs = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    script = [(1.0, cv) for cv in cvs]
    states, _ = run_script(script, window=5, cv_tol_kcal=0.01)
    assert states[-1].corr_ok is True
    assert states[-1].cv_ok is False
    assert states[-1].cv_improvement == pytest.approx(0.5)
    assert not any(s.converged for s in states)


def test_cv_criterion_needs_the_plateau_to_predate_the_window():
    """An improvement *inside* the window still counts as improving."""
    cvs = [1.0, 0.9, 0.4, 0.4, 0.4, 0.4, 0.4]
    states, _ = run_script([(1.0, cv) for cv in cvs], window=5, cv_tol_kcal=0.01)
    final = states[-1]
    assert final.cv_best_before_window == pytest.approx(0.9)
    assert final.cv_best_in_window == pytest.approx(0.4)
    assert final.cv_improvement == pytest.approx(0.5)
    assert final.cv_ok is False
    assert final.corr_ok is True  # the other criterion is already satisfied
    assert final.converged is False


def test_cv_criterion_passes_on_a_plateau():
    cvs = [1.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
    states, _ = run_script([(1.0, cv) for cv in cvs], window=5, cv_tol_kcal=0.01)
    final = states[-1]
    assert final.cv_best_before_window == pytest.approx(0.4)
    assert final.cv_best_in_window == pytest.approx(0.4)
    assert final.cv_improvement == pytest.approx(0.0)
    assert final.cv_ok is True
    assert final.converged is True


def test_cv_tolerance_absorbs_a_tiny_residual_improvement():
    cvs = [0.405, 0.404, 0.403, 0.402, 0.401, 0.400, 0.399]
    states, _ = run_script([(1.0, cv) for cv in cvs], window=5, cv_tol_kcal=0.01)
    assert states[-1].cv_improvement == pytest.approx(0.005)
    assert states[-1].cv_ok is True
    states, _ = run_script([(1.0, cv) for cv in cvs], window=5, cv_tol_kcal=0.001)
    assert states[-1].cv_ok is False


def test_missing_cv_is_reported_and_does_not_block():
    script = [(1.0, None)] * 7
    states, _ = run_script(script, window=5)
    assert states[-1].cv_ok is None
    assert any("no CV RMSE" in n for n in states[-1].notes)
    assert states[-1].converged is True  # nothing to test cannot be a blocker


def test_require_cv_false_uses_the_correction_alone():
    cvs = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    states, _ = run_script(
        [(1.0, cv) for cv in cvs], window=5, require_cv=False, cv_tol_kcal=0.01
    )
    assert states[-1].cv_ok is False
    assert states[-1].converged is True


# ------------------------------------------------------------ the grid


def test_convergence_grid_is_the_full_grid_when_it_fits():
    m = ConvergenceMonitor(2, ConvergenceSettings(grid_step_deg=15.0))
    assert m.n_grid_nodes == 24 ** 2
    assert m.grid_note is None


def test_convergence_grid_is_subsampled_and_says_so():
    m = ConvergenceMonitor(3, ConvergenceSettings(grid_step_deg=15.0, grid_max_nodes=500))
    assert m.n_grid_nodes == 500
    assert "subsampled" in m.grid_note
    states, _ = run_script([(1.0, 1.0)] * 2, grid_step_deg=15.0)
    assert states[0].notes  # the first-fit note is present


def test_each_criterion_is_individually_inspectable():
    states, _ = run_script([(1.0, 1.0)] * 7, window=5)
    s = states[-1]
    for attr in (
        "corr_change", "corr_change_window", "corr_ok",
        "cv_rmse", "cv_best_in_window", "cv_best_before_window",
        "cv_improvement", "cv_ok", "converged", "n_fits", "n_points",
    ):
        assert hasattr(s, attr)
    assert "corr:" in s.describe() and "cv:" in s.describe()


# ======================================================================
# the minimal fitter against a known answer
# ======================================================================


def surface_points(surf: SyntheticSurface, n: int, seed: int = 0):
    comp = surf.computer()
    sampler = Sampler(surf.d, SamplingSettings(seed=seed))
    targets = sampler.next_batch(n)
    return [comp.compute(i, t) for i, t in enumerate(targets)]


def test_fitter_recovers_the_planted_coefficients_exactly():
    surf = SyntheticSurface(d=2, seed=7)
    fitter = MinimalLLSFitter(2)
    pts = surface_points(surf, 80, seed=3)
    fit = fitter.fit(pts)
    assert fit.rmse_train == pytest.approx(0.0, abs=1e-9)
    assert fit.rmse_cv == pytest.approx(0.0, abs=1e-9)
    assert fit.rank == fit.n_params
    for (q, n), (amp, phase) in surf.planted_terms().items():
        ps = fit.parameter_sets[fitter.quartet_keys[q]]
        term = next(t for t in ps.terms if t.periodicity == n)
        assert term.pk == pytest.approx(amp, abs=1e-8)
        assert term.phase == pytest.approx(phase, abs=1e-6)
        assert term.pk >= 0.0


def test_fitter_n_free_params_matches_the_design_matrix():
    fitter = MinimalLLSFitter(3)
    assert fitter.n_free_params == 1 + 2 * 5 * 3
    X = fitter.design_matrix(np.zeros((10, 3)))
    assert X.shape == (10, fitter.n_free_params)


def test_tied_dihedrals_share_one_parameter_set():
    fitter = MinimalLLSFitter(2, quartet_keys=["c3-c3-c3-c3", "c3-c3-c3-c3"])
    assert fitter.unique_keys == ["c3-c3-c3-c3"]
    assert fitter.n_free_params == 1 + 2 * 5
    assert fitter.design_matrix(np.zeros((4, 2))).shape[1] == 11


def test_fitter_reports_noise_as_rmse():
    surf = SyntheticSurface(d=2, seed=7, noise=0.1)
    fit = MinimalLLSFitter(2).fit(surface_points(surf, 200, seed=4))
    assert 0.03 < fit.rmse_train < 0.2


def test_fitter_excludes_failures_and_never_fits_nan():
    surf = SyntheticSurface(d=2, seed=7, fail_prob=0.3)
    pts = surface_points(surf, 120, seed=5)
    n_ok = sum(1 for p in pts if p.ok)
    assert 0 < n_ok < len(pts)
    fit = MinimalLLSFitter(2).fit(pts)
    assert fit.n_points == n_ok
    assert np.all(np.isfinite(fit.residuals))
    assert any("excluded from the fit" in w for w in fit.warnings)
    assert fit.rmse_train == pytest.approx(0.0, abs=1e-9)


def test_duplicate_points_are_collapsed_once():
    surf = SyntheticSurface(d=2, seed=7)
    comp = surf.computer()
    pts = [comp.compute(i, (15.0 * i, -30.0)) for i in range(30)]
    # the same node reached twice, and the +180/-180 spelling of one node
    pts.append(comp.compute(100, (15.0 * 3, -30.0)))
    pts.append(comp.compute(101, (180.0, -30.0)))
    pts.append(comp.compute(102, (-180.0, -30.0)))
    fit = MinimalLLSFitter(2).fit(pts)
    unique = len({tuple(np.round(p.angles_mm, 6)) for p in pts})
    assert fit.n_points == unique
    assert fit.n_points < len(pts)
    assert any("duplicate" in w for w in fit.warnings)


def test_fitter_refuses_when_nothing_is_usable():
    surf = SyntheticSurface(d=2, seed=7, fail_prob=1.0)
    pts = surface_points(surf, 10, seed=5)
    with pytest.raises(ValueError, match="no usable points"):
        MinimalLLSFitter(2).fit(pts)


def test_underdetermined_fit_is_flagged_loudly():
    surf = SyntheticSurface(d=2, seed=7)
    fit = MinimalLLSFitter(2).fit(surface_points(surf, 10, seed=5))
    assert any("UNDERDETERMINED" in w for w in fit.warnings)
    assert fit.rmse_cv is None  # never fabricated


@pytest.mark.parametrize("cls", [MinimalLLSFitter, ProductionFitter])
def test_angle_source_picks_the_right_array_with_a_visible_fallback(cls):
    """Both fitters must read the same array for a given angle_source."""
    from parametrizani2.types import SamplePoint

    p = SamplePoint(
        point_id=0,
        target=(5.0, 6.0),
        angles_ref=(3.0, 4.0),
        angles_mm=(1.0, 2.0),
        e_ref=1.0,
        e_mm=0.0,
        ok=True,
    )

    def angles(source):
        return tuple(cls(2, settings=FitSettings(angle_source=source)).angles_of(p))

    assert angles("mm") == (1.0, 2.0)
    assert angles("ref") == (3.0, 4.0)
    assert angles("target") == (5.0, 6.0)
    p.angles_mm = None
    assert angles("mm") == (3.0, 4.0)      # falls back to the reference side
    p.angles_ref = None
    assert angles("mm") == (5.0, 6.0)      # and finally to the requested target


def test_an_unknown_angle_source_is_refused():
    from parametrizani2.driver import angles_for_point
    from parametrizani2.types import SamplePoint

    p = SamplePoint(point_id=0, target=(0.0,), ok=True)
    with pytest.raises(ValueError, match="angle_source"):
        angles_for_point(p, 1, "whatever")


def test_a_point_with_no_usable_angles_is_excluded_not_guessed():
    from parametrizani2.driver import angles_for_point
    from parametrizani2.types import SamplePoint

    p = SamplePoint(point_id=0, target=(float("nan"), 1.0), ok=True)
    assert angles_for_point(p, 2, "mm") is None
    # wrong dimension is also refused rather than reshaped
    q = SamplePoint(point_id=1, target=(1.0,), ok=True)
    assert angles_for_point(q, 2, "target") is None


def test_angle_source_changes_the_fit_when_the_two_sides_disagree():
    surf = SyntheticSurface(d=2, seed=7, angle_jitter_deg=2.0)
    pts = surface_points(surf, 80, seed=6)
    fits = {
        src: MinimalLLSFitter(2, settings=FitSettings(angle_source=src)).fit(pts)
        for src in ("mm", "ref", "target")
    }
    rmses = {k: v.rmse_train for k, v in fits.items()}
    assert len(set(round(v, 9) for v in rmses.values())) == 3
    assert all(r > 0 for r in rmses.values())
    # with no relaxation mismatch all three coincide and the fit is exact
    exact = SyntheticSurface(d=2, seed=7, angle_jitter_deg=0.0)
    pts0 = surface_points(exact, 80, seed=6)
    for src in ("mm", "ref", "target"):
        f = MinimalLLSFitter(2, settings=FitSettings(angle_source=src)).fit(pts0)
        assert f.rmse_train == pytest.approx(0.0, abs=1e-9)


def test_energy_cap_drops_points_and_says_how_many():
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 200, seed=7)
    full = MinimalLLSFitter(2).fit(pts)
    capped = MinimalLLSFitter(2, settings=FitSettings(energy_cap=6.0)).fit(pts)
    assert full.n_points == 200
    assert 21 < capped.n_points < 200
    assert any("energy_cap" in w for w in capped.warnings)


def test_boltzmann_weights_still_recover_an_exact_surface():
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 100, seed=7)
    weighted = MinimalLLSFitter(
        2, settings=FitSettings(weight_mode="boltzmann")
    ).fit(pts)
    assert weighted.rmse_train == pytest.approx(0.0, abs=1e-8)
    for (q, n), (amp, phase) in surf.planted_terms().items():
        term = next(
            t
            for t in weighted.parameter_sets[f"phi{q + 1}"].terms
            if t.periodicity == n
        )
        assert term.pk == pytest.approx(amp, abs=1e-6)


# ======================================================================
# the production fitter (Agent B's engine) behind the same protocol
# ======================================================================


def test_the_loop_uses_the_production_engine_by_default():
    fitter = make_fitter(2)
    assert isinstance(fitter, ProductionFitter)
    surf = SyntheticSurface(d=2, seed=7)
    loop = ActiveLoop(
        2,
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=4),
    )
    assert isinstance(loop.fitter, ProductionFitter)
    assert loop.n_min == 2 * 21


def test_production_fitter_recovers_the_planted_coefficients():
    surf = SyntheticSurface(d=2, seed=7)
    fitter = ProductionFitter(2)
    fit = fitter.fit(surface_points(surf, 80, seed=3))
    assert fit.rmse_train == pytest.approx(0.0, abs=1e-9)
    for (q, n), (amp, phase) in surf.planted_terms().items():
        ps = fit.parameter_sets[fitter.quartet_keys[q]]
        term = next((t for t in ps.terms if t.periodicity == n), None)
        assert term is not None, (q, n)
        assert term.pk == pytest.approx(amp, abs=1e-6)
        assert term.phase == pytest.approx(phase, abs=1e-4)


def test_production_fitter_states_the_design_mode_substitution():
    """`shared` needs the instance list, which the driver does not have."""
    fit = ProductionFitter(2, settings=FitSettings(design_mode="shared")).fit(
        surface_points(SyntheticSurface(d=2, seed=7), 60, seed=3)
    )
    assert any("nominal" in w for w in fit.warnings)
    assert fit.settings.design_mode == "nominal"


def test_production_fitter_excludes_failures_and_counts_them():
    surf = SyntheticSurface(d=2, seed=7, fail_prob=0.3)
    pts = surface_points(surf, 120, seed=5)
    n_ok = sum(1 for p in pts if p.ok)
    fit = ProductionFitter(2).fit(pts)
    assert fit.n_points <= n_ok
    assert any("excluded from the fit" in w for w in fit.warnings)
    with pytest.raises(ValueError, match="no usable points"):
        ProductionFitter(2).fit(
            surface_points(SyntheticSurface(d=2, seed=7, fail_prob=1.0), 10, seed=5)
        )


def test_production_fitter_drives_the_convergence_test():
    surf = SyntheticSurface(d=2, seed=11)
    loop = ActiveLoop(
        2,
        fitter=ProductionFitter(2),
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=4),
    )
    res = loop.run()
    assert res.converged
    assert res.fit.rmse_train == pytest.approx(0.0, abs=1e-9)
    assert loop.monitor.n_grid_nodes == 72 ** 2


def test_make_fitter_can_be_pinned_either_way():
    assert isinstance(make_fitter(1, prefer="minimal"), MinimalLLSFitter)
    assert isinstance(make_fitter(1, prefer="production"), ProductionFitter)
    with pytest.raises(ValueError):
        make_fitter(1, prefer="nonsense")


def test_both_fitters_agree_on_a_noiseless_surface():
    """The stub and the production engine must not disagree on easy data."""
    surf = SyntheticSurface(d=2, seed=7)
    pts = surface_points(surf, 90, seed=3)
    a = MinimalLLSFitter(2).fit(pts)
    b = ProductionFitter(2).fit(pts)
    grid = full_grid(2, 20.0)
    ca = MinimalLLSFitter(2).evaluate(a, grid)
    cb = ProductionFitter(2).evaluate(b, grid)
    # both carry their own arbitrary constant; compare the shapes
    assert np.max(np.abs((ca - ca.mean()) - (cb - cb.mean()))) < 1e-6


# ------------------------------------- the alias rule, against the engine


@pytest.mark.parametrize("step,d", [(15.0, 1), (15.0, 3), (30.0, 1), (30.0, 3),
                                    (60.0, 1), (60.0, 3)])
def test_alias_rule_predicts_the_measured_rank_loss(step, d):
    """The arithmetic rule in sampling.py must match the real design matrix.

    Cross-checks :func:`parametrizani2.sampling.alias_report` against the
    rank Agent B's engine actually measures on a grid of that step, with
    term selection off so every basis column is present.
    """
    from parametrizani2.fitting import fit_surface

    settings = FitSettings(term_search="none", design_mode="nominal")
    grid = full_grid(d, step)
    surf = SyntheticSurface(d=d, seed=5)
    result = fit_surface(
        grid,
        surf.e_ref(grid),
        surf.e_mm(grid),
        keys=[f"q{i}" for i in range(d)],
        settings=settings,
    )
    predicted = alias_report(step, settings.periodicities).lost_columns_per_set * d
    assert result.n_params - result.rank == predicted


# ======================================================================
# PointComputer: no silent failures
# ======================================================================


def test_unexpected_exception_becomes_a_recorded_failure():
    surf = SyntheticSurface(d=2, seed=1, fail_prob=1.0, fail_stage="raise")
    p = surf.computer().compute(0, (0.0, 0.0))
    assert p.ok is False
    assert p.reason.startswith("geometry:ValueError")
    assert p.e_ref is None and p.e_mm is None
    assert p.wall_time >= 0.0


def test_reference_failure_keeps_the_diagnostics():
    surf = SyntheticSurface(d=1, seed=1, fail_prob=1.0, fail_stage="reference")
    p = surf.computer().compute(3, (45.0,))
    assert p.ok is False
    assert "reference:" in p.reason
    assert p.target == (45.0,)
    assert p.point_id == 3


def test_mm_failure_is_distinguished_from_reference_failure():
    surf = SyntheticSurface(d=1, seed=1, fail_prob=1.0, fail_stage="mm")
    p = surf.computer().compute(0, (45.0,))
    assert p.ok is False
    assert p.reason.startswith("mm:")
    assert p.e_ref is not None  # the reference side did succeed and is kept


def test_targets_are_wrapped_to_the_canonical_interval():
    surf = SyntheticSurface(d=2, seed=1)
    p = surf.computer().compute(0, (200.0, -400.0))
    assert p.target == pytest.approx((-160.0, -40.0))


# ======================================================================
# the loop
# ======================================================================


def test_loop_converges_and_reports_the_guidelines(tmp_path):
    surf = SyntheticSurface(d=2, seed=11)
    loop = ActiveLoop(
        2,
        fitter=MinimalLLSFitter(2),
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=4),
    )
    res = loop.run()
    assert res.converged
    assert res.n_failed == 0
    assert res.n_ok == res.n_attempted
    g = res.guidelines
    assert g["n_free_params"] == 21
    assert g["n_min"] == 42
    assert (g["two_d_nmax"], g["four_d_nmax"], g["six_d_nmax"]) == (20, 40, 60)
    assert "6*d*nmax" in g["reached"]
    assert g["full_grid_points"] == 576
    # converged well short of the full grid
    assert res.n_ok < 150
    assert "converged" in res.report()
    assert res.fit.rmse_train == pytest.approx(0.0, abs=1e-9)


def test_the_d3_path_runs_on_the_full_5_deg_convergence_grid():
    """d=3 uses the whole 72**3 = 373,248-node metric grid, not a subsample."""
    surf = SyntheticSurface(d=3, seed=17)
    loop = ActiveLoop(
        3,
        fitter=MinimalLLSFitter(3),
        computer=surf.computer(),
        sampler=Sampler(3, SamplingSettings(seed=4)),
        settings=ActiveLoopSettings(batch_size=4),
    )
    assert loop.monitor.n_grid_nodes == 72 ** 3
    assert loop.monitor.grid_note is None
    res = loop.run()
    assert res.converged
    assert res.guidelines["n_free_params"] == 1 + 2 * 5 * 3
    assert res.guidelines["full_grid_points"] == 24 ** 3  # the *sampling* grid
    # a tiny fraction of the sampling grid
    assert res.n_ok < 0.05 * 24 ** 3


def test_n_min_gates_the_first_fit():
    surf = SyntheticSurface(d=1, seed=2)
    loop = ActiveLoop(
        1,
        fitter=MinimalLLSFitter(1),
        computer=surf.computer(),
        sampler=Sampler(1, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=2),
    )
    assert loop.n_min == 2 * 11
    res = loop.run()
    fitted = [h for h in res.history if h.fitted]
    assert fitted
    assert min(h.n_ok for h in fitted) >= loop.n_min


def test_failures_are_counted_reported_and_excluded(tmp_path):
    surf = SyntheticSurface(d=2, seed=13, fail_prob=0.25)
    store = PointStore.create(
        str(tmp_path / "run"), meta={"d": 2, "molecule": "syn"}, natoms=3
    )
    loop = ActiveLoop(
        2,
        fitter=MinimalLLSFitter(2),
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        store=store,
        settings=ActiveLoopSettings(batch_size=4),
    )
    res = loop.run()
    store.close()
    assert res.n_failed > 0
    assert res.n_ok + res.n_failed == res.n_attempted
    assert sum(res.failure_reasons.values()) == res.n_failed
    assert "synthetic non-convergence" in " ".join(res.failure_reasons)
    assert res.fit.n_points == res.n_ok
    assert np.all(np.isfinite(res.fit.residuals))
    assert "failure reasons" in res.report()
    # every failure is on disk with its reason
    assert len(PointStore.open(str(tmp_path / "run")).failed_points()) == res.n_failed


def test_a_broken_setup_stops_instead_of_looping_forever():
    surf = SyntheticSurface(d=2, seed=13, fail_prob=1.0)
    loop = ActiveLoop(
        2,
        fitter=MinimalLLSFitter(2),
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=4, max_consecutive_failures=12),
    )
    res = loop.run()
    assert not res.converged
    assert "consecutive failures" in res.stop_reason
    assert res.n_ok == 0
    assert res.fit is None


def test_sampler_exhaustion_is_an_honest_stop():
    surf = SyntheticSurface(d=1, seed=2)
    loop = ActiveLoop(
        1,
        fitter=MinimalLLSFitter(1),
        computer=surf.computer(),
        sampler=Sampler(1, SamplingSettings(seed=5, grid_step_deg=90.0)),
        settings=ActiveLoopSettings(batch_size=2, n_min=2),
    )
    res = loop.run()
    assert res.n_ok == 4
    assert "exhaust" in res.stop_reason or "no further candidate" in res.stop_reason


def test_hard_cap_stops_the_loop():
    surf = SyntheticSurface(d=2, seed=11, noise=5.0)
    loop = ActiveLoop(
        2,
        fitter=MinimalLLSFitter(2),
        computer=surf.computer(),
        sampler=Sampler(2, SamplingSettings(seed=5)),
        settings=ActiveLoopSettings(batch_size=4, max_points=60),
    )
    res = loop.run()
    assert res.n_ok >= 60
    assert "hard cap" in res.stop_reason or res.converged


# -------------------------------------------------------------- parallel


def test_parallel_batches_match_the_serial_result():
    factory = synthetic_computer_factory(2, seed=21)
    targets = [(15.0 * i, -30.0 + 15.0 * i) for i in range(8)]
    ids = list(range(8))
    serial = compute_points(targets, ids, computer_factory=factory, n_workers=1)
    parallel = compute_points(targets, ids, computer_factory=factory, n_workers=3)
    assert [p.target for p in parallel] == [p.target for p in serial]
    assert [p.ok for p in parallel] == [p.ok for p in serial]
    for a, b in zip(serial, parallel):
        assert a.e_ref == pytest.approx(b.e_ref)
        assert a.e_mm == pytest.approx(b.e_mm)


def test_parallel_needs_a_factory():
    surf = SyntheticSurface(d=2, seed=1)
    with pytest.raises(ValueError, match="computer_factory"):
        ActiveLoop(
            2,
            computer=surf.computer(),
            settings=ActiveLoopSettings(n_workers=4),
        )


# ---------------------------------------------------------------- resume


def test_resume_reproduces_an_uninterrupted_run(tmp_path):
    surf = SyntheticSurface(d=2, seed=31)
    meta = {"d": 2, "molecule": "syn"}

    def make_loop(store, **kw):
        return ActiveLoop(
            2,
            fitter=MinimalLLSFitter(2),
            computer=surf.computer(),
            sampler=Sampler(2, SamplingSettings(seed=99)),
            store=store,
            settings=ActiveLoopSettings(batch_size=4, **kw),
        )

    whole_dir = str(tmp_path / "whole")
    with PointStore.create(whole_dir, meta=meta, natoms=3) as s:
        whole = make_loop(s).run()
    assert whole.converged

    part_dir = str(tmp_path / "part")
    with PointStore.create(part_dir, meta=meta, natoms=3) as s:
        first = make_loop(s, max_points=whole.n_ok - 12).run()
    assert not first.converged
    with PointStore.open(part_dir) as s:
        second = make_loop(s).run()

    assert second.converged
    assert second.n_ok == whole.n_ok
    assert [p.target for p in second.points] == [p.target for p in whole.points]


def test_resume_after_a_crash_loses_nothing_expensive(tmp_path):
    """Kill the process mid-write, reopen, carry on."""
    surf = SyntheticSurface(d=2, seed=41)
    root = str(tmp_path / "crash")
    meta = {"d": 2, "molecule": "syn"}
    with PointStore.create(root, meta=meta, natoms=3) as s:
        ActiveLoop(
            2,
            fitter=MinimalLLSFitter(2),
            computer=surf.computer(),
            sampler=Sampler(2, SamplingSettings(seed=7)),
            store=s,
            settings=ActiveLoopSettings(batch_size=4, max_points=30),
        ).run()
        n_before = len(s)
        targets_before = [p.target for p in s.points]

    # simulate SIGKILL during the next append
    with open(os.path.join(root, "points.jsonl"), "ab") as fh:
        fh.write(b'{"point_id": 99, "target": [1.0, 2.')
    with open(os.path.join(root, "geoms.bin"), "ab") as fh:
        fh.write(b"\x00" * 13)

    with PointStore.open(root) as s:
        assert s.recovery.truncated_json_lines == 1
        assert s.recovery.truncated_geometry_bytes == 13
        assert len(s) == n_before
        assert [p.target for p in s.points] == targets_before
        res = ActiveLoop(
            2,
            fitter=MinimalLLSFitter(2),
            computer=surf.computer(),
            sampler=Sampler(2, SamplingSettings(seed=7)),
            store=s,
            settings=ActiveLoopSettings(batch_size=4),
        ).run()
    assert res.converged
    # nothing was recomputed: the first n_before targets are unchanged
    assert [p.target for p in res.points[:n_before]] == targets_before
    assert len({p.target for p in res.points}) == len(res.points)


# -------------------------------------------------- compute_target_list


def test_compute_target_list_skips_what_is_already_stored(tmp_path):
    factory = synthetic_computer_factory(2, seed=5)
    root = str(tmp_path / "grid")
    targets = [(15.0 * i, 0.0) for i in range(10)]
    with PointStore.create(root, meta={"d": 2, "molecule": "syn"}, natoms=3) as s:
        first = compute_target_list(
            targets[:6], computer_factory=factory, store=s, n_workers=1
        )
    assert first["n_computed"] == 6 and first["n_skipped"] == 0
    with PointStore.open(root) as s:
        second = compute_target_list(
            targets, computer_factory=factory, store=s, n_workers=1
        )
        assert second["n_skipped"] == 6
        assert second["n_computed"] == 4
        assert len(s) == 10
        assert len({p.target for p in s.points}) == 10


def test_compute_target_list_reports_failures_honestly(tmp_path):
    factory = synthetic_computer_factory(2, seed=5, fail_prob=0.5)
    root = str(tmp_path / "grid")
    targets = [(15.0 * i, 30.0) for i in range(20)]
    with PointStore.create(root, meta={"d": 2, "molecule": "syn"}, natoms=3) as s:
        stats = compute_target_list(
            targets, computer_factory=factory, store=s, n_workers=1
        )
        assert stats["n_ok"] + stats["n_failed"] == 20
        assert stats["n_failed"] > 0
        assert sum(stats["failure_reasons"].values()) == stats["n_failed"]
        assert s.failure_summary() == stats["failure_reasons"]
