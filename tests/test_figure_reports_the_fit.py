"""Audit finding G-5: the default figure misreported the fit by 7.9x.

`figures/surfaces.png` from a shipped-default run was titled *"the 300
sampled points (RMSE 1.335 kcal/mol, relative)"* while its residual panel was
titled **"fit - reference   RMS 10.556 kcal/mol"** — the same fit, two numbers
7.9x apart, in the figure a user is most likely to look at.

Cause: `_figures_for_fit` rebuilt the plotted `e_fit` from the **driven specs
only**, so `amber_correction` saw 2 of 11 `shared` parameter sets and one
instance of each instead of several.  It was evaluating a different model from
the one that had been fitted.  On 1-butanol the same shape holds: the fit has
**7** parameter sets and the driven quartets are **2** of them.

The fix threads the fit's own `FitData` into the figure and evaluates
`fitting.fitted_energies` on the blocks the fit actually used, so the panel
describes the fitted model.  The fallback is kept for callers that have no
`FitData`, and it now warns that its residual does not describe the fit.
"""

from __future__ import annotations

import inspect
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def test_the_figure_helper_accepts_the_fits_own_data():
    """The contract: the figure can be given the model it is drawing."""
    from parametrizani2 import cli

    params = inspect.signature(cli._figures_for_fit).parameters
    assert "data" in params, (
        "_figures_for_fit must accept the FitData, or it cannot know which "
        "model was fitted (audit G-5)"
    )
    assert params["data"].default is None
    doc = cli._figures_for_fit.__doc__ or ""
    assert "G-5" in doc


def _butanol_fit():
    pytest.importorskip("rdkit")
    grid = os.path.join(REPO, "benchmarks", "ground_truth", "butanol_grid.npz")
    if not os.path.isfile(grid):
        pytest.skip("the butanol grid is not in this checkout")
    import warnings

    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.gtfit import full_grid_fit
    from parametrizani2.types import FitSettings

    gt = load_ground_truth("butanol")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, _rmse = full_grid_fit(
            gt, design_mode="shared", angle_source="mm",
            settings=FitSettings(design_mode="shared", angle_source="mm"),
        )
    return gt, res


def test_the_driven_quartets_are_a_strict_subset_of_the_fitted_sets():
    """The precondition for the bug: more sets than driven quartets.

    If this ever stopped being true for `shared` mode the bug could not
    occur -- so it is worth asserting that the dangerous shape is the normal
    one, and that the figure is therefore not accidentally correct.
    """
    gt, res = _butanol_fit()
    driven = set(gt.meta["quartet_keys"])
    fitted = set(res.parameter_sets)
    assert driven, "no driven quartets recorded on the grid"
    assert driven <= fitted
    assert len(fitted) > len(driven), (
        "shared mode must fit more parameter sets than the driven quartets, "
        "or audit G-5 could not have happened"
    )
    assert len(driven) == 2 and len(fitted) == 7


def test_evaluating_only_the_driven_quartets_gives_a_different_model():
    """Quantifies the misreport that the figure was showing.

    Not an assertion about 10.556 (that was guaiacol); it asserts the
    *mechanism* -- that dropping the non-driven sets and the instance axis
    changes the residual materially, on this project's own molecule.
    """
    from parametrizani2 import fitting

    gt, res = _butanol_fit()
    e_ref = np.asarray(gt.e_ref, dtype=float)
    e_mm = np.asarray(gt.e_mm, dtype=float)
    angles = np.asarray(gt.arrays["angles_mm"], dtype=float)

    # what the OLD figure built: one column per driven spec, driven sets only
    keys = list(gt.meta["quartet_keys"])
    blocks = {}
    for key in dict.fromkeys(keys):
        cols = [i for i, k in enumerate(keys) if k == key]
        blocks[key] = angles[:, cols]
    present = {k: v for k, v in blocks.items() if k in res.parameter_sets}
    corr = fitting.amber_correction(res.parameter_sets, present)
    e_fig_old = e_mm + np.asarray(corr, dtype=float)

    def centred_rms(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        good = np.isfinite(a) & np.isfinite(b)
        da = a[good] - a[good].mean()
        db = b[good] - b[good].mean()
        return float(np.sqrt(np.mean((da - db) ** 2)))

    old_rms = centred_rms(e_ref, e_fig_old)
    # the fit's own residual, which is what the panel claims to show.
    # 0.2660 -> 0.2325 on 2026-12-09: the branch-consistency fix lowered
    # 1-butanol's E_MM at 254 nodes and the shipped fit stops at 1e-7
    # (reports/changes/branch_consistent_emm.md).
    # 0.2325 -> 0.2335 on 2026-12-10: the CV folds are keyed on the points,
    # not their row positions (audit items 5/13,
    # reports/changes/row_order_invariance.md); the search keeps 29 columns
    # and the penalty is 1e-8.  Provisional: re-derived by the reference-side
    # regeneration.
    # 0.2335 -> 0.2330 on 2026-12-10, re-derived by that regeneration
    # (reports/changes/branch_consistent_eref.md): one e_ref node of 576
    # re-minimised; the penalty is still 1e-8.
    assert res.rmse_train == pytest.approx(0.2330, abs=2e-4)
    assert old_rms > 2.0 * res.rmse_train, (
        f"the driven-only evaluation gives {old_rms:.4f} against the fit's "
        f"{res.rmse_train:.4f}; if these agreed, G-5 would not be a bug"
    )


def test_the_fits_own_blocks_reproduce_its_training_rmse():
    """The fix, stated as the property the figure needs.

    `fitted_energies` over the fit's own blocks must reproduce `rmse_train` --
    that is precisely what makes the residual panel describe the fitted
    model.
    """
    pytest.importorskip("rdkit")
    import warnings

    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.gtfit import (
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
        points_with_instances,
    )
    from benchmarks.unseen.export_grid import unseen_system  # noqa: F401
    from parametrizani2 import fitting
    from parametrizani2.types import FitSettings

    grid = os.path.join(REPO, "benchmarks", "ground_truth", "butanol_grid.npz")
    if not os.path.isfile(grid):
        pytest.skip("the butanol grid is not in this checkout")
    gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)

    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology in this checkout")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = instances_on_zeroed_type_bonds(gt, sysinfo)
        points = points_with_instances(gt, instances, side="mm")
        fs = FitSettings(design_mode="shared", angle_source="mm")
        from benchmarks.validation.gtfit import specs_from_grid

        data = fitting.build_fit_data(points, specs_from_grid(gt), instances, fs)
        res = fitting.fit(data, fs)
        e_fit = fitting.fitted_energies(res, data.angles, data.e_mm)

    e_ref = np.asarray(data.e_ref, dtype=float)
    da = e_ref - e_ref.mean()
    db = np.asarray(e_fit, float) - np.asarray(e_fit, float).mean()
    rms = float(np.sqrt(np.mean((da - db) ** 2)))
    assert rms == pytest.approx(res.rmse_train, rel=1e-6), (
        "fitted_energies over the fit's own blocks must reproduce the "
        "training RMSE; if it does not, the figure cannot be trusted either"
    )
