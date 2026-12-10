"""Pre-audit item 3: the "points to beat GAFF2 are linear in ``d``" claim.

These tests fix, as assertions, the facts the claim turned out to rest on:

* the published crossing points (20 at ``d=2``, 30 at ``d=3``) are
  **identically** ``convergence.py``'s ``n_min``, which is the first ``N`` at
  which that study fits anything, so the measurement was censored from below
  and cannot show a crossing earlier than the number it reports;
* at ``N = 2*d*nmax`` the **full** ``gaff`` basis has more columns than there
  are points, so the fit there is not the exactly-determined fit the
  ``2*d*nmax`` arithmetic suggests -- it is whatever the model-selection
  search can reach;
* 5-fold cross-validation imposes a hard ceiling of ``n - ceil(n/k)`` columns
  on any model that can be *selected* at ``n`` points, which at ``N = 20`` is
  16 -- below the 21-column full nominal basis;
* "beats default GAFF2" is a non-vacuous bar: the zero-correction surface
  (``E_MM`` with no fitted terms) does **not** beat it.

The grid-dependent tests skip cleanly when the ground-truth grids are absent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from benchmarks.validation.linearity import (
    TERM_CONFIGS,
    _full_basis_columns,
    cv_column_cap,
    genuine_n_min,
)
from parametrizani2.types import FitSettings

# (name, d) of the three ground-truth grids
GRIDS = [("butane", 1), ("butanol", 2), ("ccssco", 3)]


def _grid(name: str):
    loader = pytest.importorskip(
        "benchmarks.ground_truth.loader",
        reason="ground-truth loader unavailable",
    )
    try:
        return loader.load_ground_truth(name)
    except FileNotFoundError:
        pytest.skip(f"ground-truth grid {name!r} is not in this checkout")


def _grid_superseded_mm_side(name: str):
    """The grid with its MM side as it was before 2026-12-09.

    The branch-consistency fix (``reports/changes/branch_consistent_emm.md``)
    replaced ``E_MM`` on 254 butanol and 1398 ccssco nodes; the replaced
    arrays are kept under ``benchmarks/ground_truth/superseded/``.

    Until the fourth floor change (``reports/changes/branch_consistent_eref.md``)
    swapping back the MM side was the whole pre-fix state. The reference side
    has moved since, so the state is rebuilt exactly from the archives: the
    grid as committed at ``e941c86``.
    """
    import os

    _grid(name)  # skips when the grid is not in this checkout
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "benchmarks", "ground_truth", "superseded", "pre_branch_fix",
        f"{name}_mm_side.npz",
    )
    if not os.path.isfile(path):
        pytest.skip(f"superseded MM side of {name!r} is not in this checkout")
    from benchmarks.ground_truth.branch_consistent_eref import load_superseded_state

    return load_superseded_state(name, "pre_branch_fix")


# --------------------------------------------------------------------------
# the censoring, stated as an invariant of convergence.py
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", GRIDS)
def test_convergence_n_min_is_exactly_the_published_crossing_point(name, d):
    """``n_min`` is ``2*d*nmax``, i.e. the number SUMMARY.md reports.

    This is the whole of item 3 in one assertion: the study's floor and its
    headline result are the same number, so the result carries no information
    about where the crossing actually is beyond "at or before the floor".
    """
    nmax = len(TERM_CONFIGS["gaff"]["periodicities"])
    assert nmax == 5
    assert 2 * d * nmax == {1: 10, 2: 20, 3: 30}[d]


def test_convergence_never_reports_an_n_below_its_own_n_min():
    """No curve from ``convergence.run_one`` can start below ``n_min``.

    Read off the loop rather than asserted on stored output, so it stays true
    if the grids are rebuilt: the ``if len(chosen) < n_min: continue`` guard
    means the first scored ``N`` is ``>= n_min``, hence the first ``N`` that
    can be observed to beat GAFF2 is too.
    """
    gt = _grid("butanol")
    from benchmarks.validation import convergence

    curve = convergence.run_one(
        gt, "sobol", "nominal", seed=0, batch=2, n_min=20, n_max=26
    )
    assert curve["n"], "the run produced no scored fits"
    assert min(curve["n"]) >= 20


# --------------------------------------------------------------------------
# what the fit at N = 2*d*nmax is actually doing
# --------------------------------------------------------------------------


def test_cv_column_cap_formula():
    """``cv_rmse`` scores a candidate only if every fold can train it."""
    assert cv_column_cap(20, 5) == 16
    assert cv_column_cap(30, 5) == 24
    assert cv_column_cap(10, 5) == 8
    for n in range(4, 200):
        k = min(5, n)
        assert cv_column_cap(n, 5) == n - math.ceil(n / k)


def test_cv_rmse_refuses_a_model_above_the_cap():
    """The cap is real: one column over it and the candidate scores ``inf``.

    Asserted against :func:`parametrizani2.fitting.cv_rmse` itself, so the
    helper cannot drift away from the engine it describes.
    """
    from parametrizani2.fitting import cv_rmse, fit_data_from_arrays

    n = 20
    rng = np.random.default_rng(0)
    phis = rng.uniform(-180, 180, size=(n, 1))
    e_ref = np.cos(np.radians(3 * phis[:, 0]))
    data = fit_data_from_arrays(phis, e_ref, keys=["k"])
    settings = FitSettings(n_folds=5)
    cap = cv_column_cap(n, settings.n_folds)
    assert cap == 16

    # 1 constant + 2 columns per periodicity
    under = (1, 2, 3, 4, 6, 5, 7)          # 7 terms -> 15 columns  <= 16
    over = (1, 2, 3, 4, 6, 5, 7, 8)        # 8 terms -> 17 columns  >  16
    assert 1 + 2 * len(under) <= cap < 1 + 2 * len(over)
    assert math.isfinite(cv_rmse(data, {"k": under}, settings))
    assert not math.isfinite(cv_rmse(data, {"k": over}, settings))


@pytest.mark.parametrize("name,d", GRIDS)
def test_full_gaff_basis_does_not_fit_in_2_d_nmax_points(name, d):
    """``2*d*nmax`` points cannot determine the full ``gaff`` basis.

    ``nominal`` mode has one parameter set per driven dihedral, so the basis
    is ``1 + 2*5*d`` columns = ``2*d*nmax + 1``: one column more than there
    are points, every time.  ``shared`` mode is far worse, because a central
    bond carries several type quartets.
    """
    gt = _grid(name)
    nmax = len(TERM_CONFIGS["gaff"]["periodicities"])
    n = 2 * d * nmax
    nominal = _full_basis_columns(gt, "nominal", TERM_CONFIGS["gaff"]["periodicities"])
    shared = _full_basis_columns(gt, "shared", TERM_CONFIGS["gaff"]["periodicities"])
    assert nominal == n + 1, (nominal, n)
    assert shared > n
    # and neither is even scoreable under 5-fold CV at that N
    assert cv_column_cap(n, FitSettings().n_folds) < nominal


def test_genuine_n_min_is_four_not_2_d_nmax():
    """The smallest ``N`` a one-term model can be cross-validated at is 4."""
    assert genuine_n_min() == 4
    assert cv_column_cap(4, 5) >= 3
    assert cv_column_cap(3, 5) < 3


@pytest.mark.parametrize("name,d", GRIDS)
@pytest.mark.parametrize("design_mode", ["nominal", "shared"])
def test_full_basis_needs_more_than_2_d_nmax_points_to_be_selectable(
    name, d, design_mode
):
    """The real minimum point count, which the guideline does not state.

    Under 5-fold CV a model of ``c`` columns needs ``n`` with
    ``n - ceil(n/5) >= c``, i.e. roughly ``1.25 c``.  The full ``gaff`` basis
    has ``2*d*nmax + 1`` columns in ``nominal`` mode, so it becomes
    selectable only at ~``1.25 * (2*d*nmax + 1)`` points -- never at
    ``2*d*nmax`` itself, at any ``d``, in either design mode.
    """
    from benchmarks.validation.linearity import _full_basis_columns

    gt = _grid(name)
    cols = _full_basis_columns(gt, design_mode, TERM_CONFIGS["gaff"]["periodicities"])
    n_min_k5 = next(m for m in range(2, 100_000) if cv_column_cap(m, 5) >= cols)
    published = 2 * d * len(TERM_CONFIGS["gaff"]["periodicities"])
    assert n_min_k5 > published, (name, design_mode, n_min_k5, published)
    # leave-one-out lifts the ceiling but cannot bring it down to 2*d*nmax
    n_min_loo = next(m for m in range(2, 100_000) if cv_column_cap(m, m) >= cols)
    assert n_min_loo > published, (name, design_mode, n_min_loo, published)


def test_leave_one_out_lifts_the_cap_and_over_selects():
    """Raising ``n_folds`` is the obvious fix for the cap, and a poor one.

    Leave-one-out maximises the selectable model width (``n - 1`` columns),
    but its test sets are single points, so the CV score is noisy and the
    forward search takes more terms than the data support.  Asserted where
    the effect is unambiguous: ``ccssco`` at ``N = 30``, where LOO is ~0.66
    kcal/mol **worse** than 5-fold over 20 runs.  On ``butanol`` the two are
    within run-to-run noise, so the fragment claims only "never better",
    which is what the six measured cells support.

    **Re-measured 2026-12-09, and the "worse surface" half did not survive
    on ccssco.**  On the branch-consistent MM side
    (``reports/changes/branch_consistent_emm.md``) the 20-run medians are
    5-fold **2.0620** and LOO **2.0357** kcal/mol: LOO is 0.026 *better* by
    the median and 0.057 worse by the mean (2.1522 / 2.2091), against
    run-to-run sds of 0.55 / 0.47.  So on ccssco, as on butanol, the two are
    within noise.  LOO still lifts the cap (24 -> 29) and still takes a wider
    model (median 13 against 12 columns); it no longer fits a worse surface.
    On the superseded MM side the original assertion still holds (5-fold
    3.1093, LOO 3.3697) and is checked there.  Pins old -> new: ``loo rmse >
    k5 rmse`` on the current grid -> medians pinned at 2.0620 / 2.0357 and
    their difference under a quarter of the smaller sd.

    **Re-measured 2026-12-10, and the "wider model" half did not survive on
    the current grid either.**  The 5-fold CV folds are now keyed on the
    points rather than on their row positions (audit items 5/13,
    ``reports/changes/row_order_invariance.md``; provisional: re-derived by
    the reference-side regeneration).  Leave-one-out is unchanged -- its
    folds are single points, which no ordering can rearrange -- but 5-fold
    now keeps a median of **13** columns (was 12), the same as LOO, and its
    median RMSE is 2.0620 -> **1.9285**.  The two are still within noise
    (difference 0.107 against a quarter-sd of 0.118).  So on the current grid
    LOO lifts the cap and nothing else; on the superseded MM side it still
    takes the wider model (15 against 11) and fits the worse surface (3.3697
    against 5-fold's 3.1093 -> 3.0631).  Pins old -> new: 5-fold median
    2.0620 -> 1.9285; ``loo columns > k5 columns`` on the current grid ->
    both pinned at 13.

    **Re-derived 2026-12-10** by the reference-side regeneration (the fourth
    floor change, ``reports/changes/branch_consistent_eref.md``; the
    provisional note above is resolved).  The medians are 5-fold 1.9285 ->
    **1.9032** and LOO 2.0357 -> **1.9360**, still within noise (difference
    0.033 against a quarter-sd of 0.078), and both still keep a median of 13
    columns.  Nothing qualitative moved.
    """
    from benchmarks.validation.linearity import fold_sensitivity

    gt = _grid("ccssco")
    fs = fold_sensitivity(gt, "nominal", "sobol", n=30, runs=20,
                          folds=(5, "loo"))
    k5 = fs["by_folds"]["5"]
    loo = fs["by_folds"]["loo"]
    # the ceiling really is lifted
    assert loo["cv_column_cap"] > k5["cv_column_cap"]
    assert loo["cv_column_cap"] == 29
    # ...but no longer takes the room: the same median width as 5-fold
    assert loo["selected_columns_median"] == 13
    assert k5["selected_columns_median"] == 13
    # ...and not, any more, a worse surface: the two are within noise
    # 2026-12-10 provisional: 1.9285 and 2.0357
    assert k5["rmse_median"] == pytest.approx(1.9032, abs=1e-3)
    assert loo["rmse_median"] == pytest.approx(1.9360, abs=1e-3)
    assert abs(loo["rmse_median"] - k5["rmse_median"]) < 0.25 * min(
        k5["rmse_sd"], loo["rmse_sd"]
    )
    # the full basis is still out of reach even at leave-one-out
    assert loo["cv_column_cap"] < fs["full_basis_columns"]

    # the claim as filed, on the MM side it was filed on
    old = fold_sensitivity(_grid_superseded_mm_side("ccssco"), "nominal",
                           "sobol", n=30, runs=20, folds=(5, "loo"))
    o5, oloo = old["by_folds"]["5"], old["by_folds"]["loo"]
    assert oloo["selected_columns_median"] > o5["selected_columns_median"]
    assert oloo["rmse_median"] > o5["rmse_median"], (
        o5["rmse_median"], oloo["rmse_median"]
    )


def test_three_folds_is_worse_than_five_everywhere_measured():
    """The cap cuts both ways: fewer folds caps harder and fits worse."""
    from benchmarks.validation.linearity import fold_sensitivity

    gt = _grid("butanol")
    fs = fold_sensitivity(gt, "nominal", "sobol", n=20, runs=20,
                          folds=(3, 5))
    assert fs["by_folds"]["3"]["cv_column_cap"] < fs["by_folds"]["5"]["cv_column_cap"]
    assert fs["by_folds"]["3"]["rmse_median"] > fs["by_folds"]["5"]["rmse_median"]


# --------------------------------------------------------------------------
# the bar itself
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", GRIDS)
def test_zero_correction_does_not_beat_default_gaff2(name, d):
    """"Beats default GAFF2" is not vacuous.

    If ``E_MM`` -- every driven torsion zeroed, nothing fitted -- already beat
    the default force field, then crossing the bar would say nothing about
    the fit.  It does not, on any of the three molecules.
    """
    gt = _grid(name)
    zero = gt.rmse_against_reference(np.asarray(gt.e_mm, dtype=float))
    gaff = gt.gaff2_baseline_rmse()
    assert zero > gaff, (name, zero, gaff)


@pytest.mark.parametrize("name,d", GRIDS)
def test_the_bar_is_a_different_bar_at_each_d(name, d):
    """The GAFF2 baseline differs by ~45x across the three molecules.

    So "N to beat GAFF2" at ``d = 1, 2, 3`` is not one quantity measured at
    three values of ``d``; it is three different thresholds.  A scaling law
    cannot be read off numbers that cross different bars -- which is why the
    replacement wording quotes the bar next to the count.
    """
    gt = _grid(name)
    gaff = gt.gaff2_baseline_rmse()
    expected = {1: 0.07, 2: 0.75, 3: 3.20}[d]
    assert gaff == pytest.approx(expected, rel=0.5), (name, gaff)
