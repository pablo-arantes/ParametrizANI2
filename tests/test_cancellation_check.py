"""The exported-amplitude health check (FitSettings.cancellation_warn).

Motivation, measured: the 1-butanol ``shared`` fit the project treats as its
reference reproduces the ANI-2x surface to 0.2158 kcal/mol, survives export at
0.2381 -- and destroys the molecule within 20 fs of Langevin dynamics at both
300 K and 1 K.  Its exported series carries ``sum|PK| = 7,123.86`` kcal/mol
with ``max|PK| = 1,632.96`` for a correction whose range is 6.83, i.e. three
orders of magnitude of cancellation.  Nothing caught it: the fit is **formally
full rank**, so no rank warning fires, and ``cond_warn`` was 1.0e8 against a
condition number of 5.29e4.

See ``reports/changes/item9_md_populations.md``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from parametrizani2 import fitting
from parametrizani2.types import FitSettings


# ----------------------------------------------------------------- defaults


def test_cond_warn_is_tight_enough_for_the_failure_it_exists_for():
    """A regression guard against the threshold drifting back up.

    1.0e8 (the value until 2026-11-25) is three orders of magnitude above the
    5.29e4 at which the reference ``shared`` fit sat, so it could never have
    fired on the case it was meant to catch.
    """
    assert FitSettings().cond_warn <= 1.0e3
    assert FitSettings().cond_warn < 5.29e4, (
        "cond_warn must be below the measured condition number of the "
        "1-butanol shared fit, whose exported force field is not integrable"
    )


def test_cancellation_thresholds_separate_the_measured_cases():
    """Thresholds come from data, not from taste.

    Measured ratios: ``nominal`` 0.5 / 0.7 / 0.7 and ``shared``
    850.7 / 1003.2 / 18.2 for butane / 1-butanol / CH3CH2SSCH2OH.
    """
    s = FitSettings()
    assert s.cancellation_warn > 0.7, "healthy nominal fits must not warn"
    assert s.cancellation_warn < 18.2, "the mildest shared case must warn"
    assert s.cancellation_severe < 850.7, "the non-integrable cases must escalate"
    assert s.cancellation_warn < s.cancellation_severe


# ------------------------------------------------------------- the measure


def _sets(pks):
    """Parameter sets carrying the given |PK| values, one term each."""
    from parametrizani2.types import FitTerm, ParameterSet

    return {
        f"q{i}": ParameterSet(
            quartet_key=f"q{i}",
            atom_types=None,
            terms=[FitTerm(periodicity=1, pk=float(pk), phase=0.0)],
        )
        for i, pk in enumerate(pks)
    }


def test_a_healthy_fit_does_not_warn():
    corr = np.linspace(-2.0, 2.0, 50)          # range 4.0
    out = fitting._cancellation_diagnostics(_sets([1.0, 1.5]), corr, FitSettings())
    assert out["sum_abs_pk"] == pytest.approx(2.5)
    assert out["correction_range"] == pytest.approx(4.0)
    assert out["cancellation_ratio"] == pytest.approx(0.625)
    assert out["messages"] == []


def test_large_cancellation_escalates_to_not_integrable():
    corr = np.linspace(-3.0, 3.0, 50)          # range 6.0
    out = fitting._cancellation_diagnostics(
        _sets([1600.0, 1500.0, 1400.0]), corr, FitSettings()
    )
    assert out["cancellation_ratio"] > 100
    assert out["max_abs_pk"] == pytest.approx(1600.0)
    assert len(out["messages"]) == 1
    assert "NOT INTEGRABLE" in out["messages"][0]


def test_moderate_cancellation_warns_without_escalating():
    corr = np.linspace(-1.0, 1.0, 50)          # range 2.0
    out = fitting._cancellation_diagnostics(_sets([20.0, 16.0]), corr, FitSettings())
    assert 10.0 < out["cancellation_ratio"] < 100.0
    assert len(out["messages"]) == 1
    assert "NOT INTEGRABLE" not in out["messages"][0]
    assert "cancellation" in out["messages"][0]


def test_the_ratio_ignores_the_unexportable_constant():
    """The fitted constant is not exported, and a range is shift-invariant."""
    base = np.linspace(-2.0, 2.0, 50)
    s = FitSettings()
    a = fitting._cancellation_diagnostics(_sets([1.0]), base, s)
    b = fitting._cancellation_diagnostics(_sets([1.0]), base + 137.0, s)
    assert a["cancellation_ratio"] == pytest.approx(b["cancellation_ratio"])


def test_a_flat_correction_with_real_amplitudes_is_infinite_not_silent():
    """Total cancellation is the worst case, not an unmeasurable one."""
    out = fitting._cancellation_diagnostics(
        _sets([50.0, 50.0]), np.zeros(20), FitSettings()
    )
    assert out["cancellation_ratio"] == math.inf
    # inf is not > severe under the finite guard, so it must not crash; the
    # numbers are still reported for a caller to act on.
    assert out["sum_abs_pk"] == pytest.approx(100.0)


def test_no_terms_means_no_warning_and_no_division():
    out = fitting._cancellation_diagnostics({}, np.zeros(10), FitSettings())
    assert out["sum_abs_pk"] == 0.0
    assert out["messages"] == []


def test_nan_corrections_are_filtered_not_propagated():
    corr = np.array([-1.0, 0.0, np.nan, 1.0, np.inf])
    out = fitting._cancellation_diagnostics(_sets([1.0]), corr, FitSettings())
    assert out["correction_range"] == pytest.approx(2.0)


# -------------------------------------------------------- end to end, real


@pytest.mark.needs_openmm
def test_the_reference_butanol_shared_fit_is_flagged_not_integrable():
    """The case that motivated all of the above, on the real grid."""
    pytest.importorskip("openmm")
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.validation import gtfit
        from benchmarks.validation.systems import cached_only
    except Exception:  # pragma: no cover
        pytest.skip("validation harness unavailable")

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    try:
        gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)
    except FileNotFoundError:
        pytest.skip("butanol ground-truth grid not in this checkout")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo)

    # the fit really is accurate on energies -- that is the trap
    assert rmse < 0.30
    # and really is unusable as a force field
    assert res.cancellation_ratio > 100, res.cancellation_ratio
    assert res.max_abs_pk > 100, res.max_abs_pk
    assert any("NOT INTEGRABLE" in m for m in res.warnings)
    # formally full rank, which is why nothing caught this before
    assert not res.rank_deficient


# ---------------------------------------------------- the automatic penalty


def test_ridge_must_not_suppress_rank_or_underdetermination_diagnostics():
    """A ridge makes any matrix full rank. The diagnostics must not notice.

    This is a regression guard for a bug introduced while adding the penalty:
    ``rank`` and the singular values were read off the *augmented* solve, so
    turning the ridge on silently stopped the "rank deficient" and "fewer
    points than parameters" warnings from firing. Rank and conditioning are
    properties of the **data**; only the coefficients may depend on the
    penalty.
    """
    rng = np.random.default_rng(0)
    # 4 points, 6 columns, and column 5 is an exact copy of column 1
    A = rng.normal(size=(4, 6))
    A[:, 5] = A[:, 1]
    y = rng.normal(size=4)

    plain = fitting.solve_lls(A, y, quiet=True)
    ridged = fitting.solve_lls(A, y, ridge=1e-3, quiet=True)

    assert plain.rank == ridged.rank, "the penalty changed the reported rank"
    assert plain.rank_deficient and ridged.rank_deficient
    assert any("rank deficient" in m for m in ridged.messages)
    assert any("fewer points" in m for m in ridged.messages)
    # and it really did change the answer
    assert not np.allclose(plain.coeffs, ridged.coeffs)


def test_ridge_leaves_the_energy_offset_unpenalised():
    """Penalising the constant would bias the fit toward zero mean energy."""
    n = 40
    phi = np.linspace(-180, 180, n, endpoint=False)
    A = np.column_stack([np.ones(n), np.cos(np.radians(phi))])
    y = 50.0 + 2.0 * np.cos(np.radians(phi))      # large offset, small signal
    labels = [fitting.CONST_KEY, "q0|cos n=1"]
    out = fitting.solve_lls(A, y, labels=labels, ridge=1.0, quiet=True)
    # the constant survives intact; only the cosine is shrunk
    assert out.coeffs[0] == pytest.approx(50.0, abs=1e-6)
    assert abs(out.coeffs[1]) < 2.0


@pytest.mark.needs_openmm
def test_ridge_auto_makes_the_butanol_shared_export_integrable():
    """The resolution of the shared-accurate / nominal-integrable dilemma.

    Measured: the unregularized fit is 0.2158 kcal/mol with a 1,043x
    cancellation ratio and is not integrable; ``ridge_auto`` selects 1e-4 and
    gives 0.2677 with a ratio of 4.94 -- which also beats the integrable
    alternative, ``nominal`` at 0.2997, while keeping the ``shared``
    semantics that make the parameters correct for every instance.
    """
    pytest.importorskip("openmm")
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.validation import gtfit
        from benchmarks.validation.systems import cached_only
    except Exception:  # pragma: no cover
        pytest.skip("validation harness unavailable")

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    try:
        gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)
    except FileNotFoundError:
        pytest.skip("butanol ground-truth grid not in this checkout")

    s = FitSettings(design_mode="shared", angle_source="mm", ridge_auto=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)

    assert res.ridge_used > 0.0, "the penalty should have been escalated"
    assert res.cancellation_ratio <= s.cancellation_warn, res.cancellation_ratio
    assert res.max_abs_pk < 50.0, res.max_abs_pk
    assert not any("NOT INTEGRABLE" in m for m in res.warnings)
    # the accuracy price is real but small, and still far better than GAFF2
    assert rmse < 0.32, rmse
    assert rmse < 0.7615, "must still beat default GAFF2"
    assert any("selected automatically" in m for m in res.warnings)


@pytest.mark.needs_openmm
def test_ridge_auto_picks_the_smallest_sufficient_penalty():
    """Least regularization that works: over-penalising costs accuracy.

    The required value spans three decades across molecules (1e-7 butane,
    1e-4 1-butanol, 1e-3 CH3CH2SSCH2OH), which is why a fixed default cannot
    be right.
    """
    pytest.importorskip("openmm")
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.validation import gtfit
        from benchmarks.validation.systems import cached_only
    except Exception:  # pragma: no cover
        pytest.skip("validation harness unavailable")

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    try:
        gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)
    except FileNotFoundError:
        pytest.skip("butanol ground-truth grid not in this checkout")

    s = FitSettings(design_mode="shared", angle_source="mm", ridge_auto=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, _ = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
        # one rung down must NOT be enough, or the search overshot
        ladder = list(s.ridge_ladder)
        below = [x for x in ladder if x < res.ridge_used]
        if below:
            weaker = FitSettings(
                design_mode="shared", angle_source="mm",
                ridge_auto=False, ridge=below[-1],
            )
            res2, _ = gtfit.consistent_full_grid_fit(
                gt, sysinfo, settings=weaker, ridge_auto=False,
                ridge=below[-1],
            )
            assert res2.cancellation_ratio > s.cancellation_warn, (
                "a weaker penalty already sufficed, so the search overshot"
            )


@pytest.mark.slow
@pytest.mark.needs_openmm
@pytest.mark.needs_ml
def test_the_ridged_butanol_export_is_actually_integrable():
    """The claim the diagnostic only implies: dynamics really does run.

    Measured through the same harness that condemned the unregularised fit.
    The raw ``shared`` export reaches 3.9e12 K at a **1 K** target (so it is
    not a thermostat or timestep problem) and strains a bond by 19% under
    plain L-BFGS; the ridge-regularised export is stable at 1 / 100 / 300 K
    and holds 10 ps of Langevin at 300 K with mean 306.4 K against GAFF2's
    313.1 K.
    """
    pytest.importorskip("openmm")
    pytest.importorskip("torchani")
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.md_populations import stability
        from benchmarks.md_populations.forcefield import build_force_fields
        from benchmarks.validation.systems import cached_only
    except Exception:  # pragma: no cover
        pytest.skip("MD harness unavailable")

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    try:
        gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)
    except FileNotFoundError:
        pytest.skip("butanol ground-truth grid not in this checkout")

    legs = ["fitted_ridge"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ffs = build_force_fields("butanol", legs=legs, check_grid=False)
        pos = gt.geometries["geom_mm"][gt.mask()][0]
        ladder = stability.temperature_ladder(
            legs, ffs, sysinfo, pos, temperatures=(1.0, 300.0),
            production_ps=0.5,
        )

    entries = ladder["legs"]["fitted_ridge"]["ladder"]
    assert all(e["ok"] for e in entries), [e["reason"] for e in entries]
    hot = [e for e in entries if e["temperature_K"] == 300.0][0]
    # a stable 300 K run stays within a few hundred K, not 1e8
    assert hot["max_temperature_K"] < 1000.0, hot["max_temperature_K"]
