"""The shipped fit is a function of the point set, not of its storage order.

Audit referee items 5 and 13 (A-P3, S-P3, finding 19b).  ``_fold_indices``
used to draw the CV folds as ``default_rng(random_state).permutation(n)`` over
row *positions*.  The greedy term search scores every candidate on those
folds, so reordering the same points selected different terms, and
``ridge_auto`` -- deterministic *given* the term set -- then selected a
different penalty for the different term set: on the grids as they stand,
acetanilide's 10 orders gave lambda in {0, 1e-5, 1e-4} and 21 to 35 columns.

The folds are now keyed on each point's own driven angles (a SplitMix64 hash
salted with ``random_state``, :func:`fitting._fold_order`), and
:func:`fitting.fit` solves on that canonical order, so a permutation of the
input changes nothing but the order of the per-point outputs.  Measured over
10 orders on all five grids by
``benchmarks/validation/row_order_invariance.py`` ->
``reports/data/row_order_invariance.json``.

Also here: a ``ridge_auto`` that walks its whole ladder without reaching the
threshold says so loudly (a ``RuntimeWarning``, ``FitResult.ridge_failed``,
``run.json``), instead of logging at INFO and shipping the unregularised fit.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import fitting  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

#: permutations per grid in the live tests (the JSON has 10 per grid)
N_PERM = 3
#: bound for the committed records, written on macOS arm64, where the fit is
#: bit-identical under permutation
TOL = 1.0e-12
#: bound for continuous values of a *live* fit: relative, normwise for vectors
#: (relative to the vector's largest entry). The discrete choices (terms,
#: folds, lambda) are compared exactly everywhere. Continuous values are
#: bit-identical with Accelerate (macOS) and OpenBLAS (the core CI jobs), but
#: not with MKL, which the conda full stack on Linux links. There a permuted
#: fit differed from the base fit by up to 1.5e-11 in its coefficients
#: (largest entry 1.5e5) and 2.7e-11 relative in its CV RMSE (CI run
#: 48668278604, 2026-12-10). The solver sees the same canonical matrix, so
#: the likely cause is MKL returning different bits for the same input
#: (unless MKL_CBWR is set), not the order; not verified. Until then these
#: used TOL as an absolute bound; owner decision, 2026-12-10.
RTOL = 1.0e-10


def _close_normwise(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(float(np.max(np.abs(b))) if b.size else 0.0,
                np.finfo(float).tiny)
    return float(np.max(np.abs(a - b))) <= RTOL * scale if b.size else True
#: ``_fold_order`` of ``[-180, -90, 0, 90, 179.9999999]`` (energies
#: ``[0, 1, 2, 3, 0.5]``) at random_state 0, measured 2026-12-10 when the
#: keyed folds were introduced
PINNED_ORDER = [1, 2, 3, 0, 4]


# ==========================================================================
# helpers
# ==========================================================================


def _grid(name):
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth

    if name == "acetanilide":
        from benchmarks.unseen.export_grid import unseen_system
        from benchmarks.unseen.molecules import UNSEEN_DIR

        if not os.path.isfile(os.path.join(UNSEEN_DIR, f"{name}_grid.npz")):
            pytest.skip(f"{name} grid not in this checkout")
        gt = load_ground_truth(name, root=UNSEEN_DIR, zeroing="type",
                               with_geometries=True)
        return gt, unseen_system(name)
    from benchmarks.validation.systems import cached_only

    grids = os.path.join(REPO, "benchmarks", "ground_truth")
    for suffix in ("_grid.npz", "_emm_typelevel.npz", "_geoms.npz"):
        if not os.path.isfile(os.path.join(grids, f"{name}{suffix}")):
            pytest.skip(f"{name}{suffix} not in this checkout")
    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached {name} topology")
    return load_ground_truth(name, zeroing="type", with_geometries=True), sysinfo


def _assert_same_fit(a, b, what):
    assert a.term_sets == b.term_sets, f"{what}: different active terms"
    assert a.ridge_used == b.ridge_used, f"{what}: different lambda"
    assert a.ridge_failed == b.ridge_failed, what
    assert list(a.column_labels) == list(b.column_labels), what
    assert _close_normwise(np.append(a.coefficients, a.constant),
                           np.append(b.coefficients, b.constant)), (
        f"{what}: coefficients moved")
    # each term as its Cartesian amplitude (PK cos PHASE, PK sin PHASE): the
    # phase of a near-zero PK is not determined, and the wrap at +-180 is
    # handled, so this is the comparison of the exported potential itself
    amp_a, amp_b = [], []
    for key, ps in a.parameter_sets.items():
        other = b.parameter_sets[key]
        assert [t.periodicity for t in ps.terms] == \
            [t.periodicity for t in other.terms], f"{what}: {key}"
        for t, u in zip(ps.terms, other.terms):
            for v, out in ((t, amp_a), (u, amp_b)):
                ph = np.deg2rad(v.phase)
                out += [v.pk * np.cos(ph), v.pk * np.sin(ph)]
    assert _close_normwise(amp_a, amp_b), f"{what}: PK/PHASE moved"
    assert a.rmse_train == pytest.approx(b.rmse_train, rel=RTOL), what
    assert (a.rmse_cv is None) == (b.rmse_cv is None), what
    if a.rmse_cv is not None:
        assert a.rmse_cv == pytest.approx(b.rmse_cv, rel=RTOL), what
    assert a.cancellation_ratio == pytest.approx(
        b.cancellation_ratio, rel=RTOL), what


def _synthetic(n=60, seed=3, spectators=2):
    """A shared-style FitData: one driven set, one spectator set."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-180, 180, n)
    spect = (phi[:, None] + rng.normal(0, 3, (n, spectators))
             + 120.0 * np.arange(1, spectators + 1))
    y = (1.5 * np.cos(np.radians(phi)) + 0.7 * np.cos(np.radians(3 * phi))
         + rng.normal(0, 0.05, n))
    return fitting.FitData(
        angles={"a-b-c-d": phi[:, None], "h-b-c-d": spect},
        e_ref=y, e_mm=np.zeros(n), weights=np.ones(n),
        driven_keys=["a-b-c-d"], driven_angles=phi[:, None],
    )


def _fold_sets(data, settings):
    """Each fold's test set, as a set of point identities (row content)."""
    out = []
    for _train, test in fitting._fold_indices(data, settings):
        out.append(frozenset(
            (round(float(data.driven_angles[i, 0]), 9),
             round(float(data.e_ref[i]), 12)) for i in test))
    return out


# ==========================================================================
# 1. the fold assignment itself
# ==========================================================================


@pytest.mark.parametrize("selection", ["kfold", "holdout"])
def test_a_permutation_moves_no_point_to_another_fold(selection):
    data = _synthetic()
    s = FitSettings(model_selection=selection)
    want = _fold_sets(data, s)
    rng = np.random.default_rng(20261210)
    for _ in range(5):
        perm = rng.permutation(data.n_points)
        assert _fold_sets(data.take(perm), s) == want


def test_folds_are_balanced_and_partition_the_points():
    data = _synthetic(n=37)
    for seed in range(5):
        folds = fitting._fold_indices(data, FitSettings(random_state=seed))
        tests = [t for _tr, t in folds]
        assert len(tests) == 5
        sizes = sorted(len(t) for t in tests)
        assert sizes[-1] - sizes[0] <= 1, sizes
        everything = np.sort(np.concatenate(tests))
        assert np.array_equal(everything, np.arange(data.n_points))
        for train, test in folds:
            assert not set(train) & set(test)
            assert len(train) + len(test) == data.n_points


def test_random_state_still_reshuffles_the_folds():
    """Keyed folds must not freeze the partition: a seed still chooses it."""
    data = _synthetic()
    parts = {frozenset(_fold_sets(data, FitSettings(random_state=s)))
             for s in range(6)}
    assert len(parts) == 6, "different random_state gave identical folds"


def test_the_hash_is_pinned():
    """SplitMix64 is integer arithmetic: the same keys on every platform.

    Pinned so that a silent change of hash (or of rounding) -- which would
    move every fold, and with it every selected model -- fails here first.
    """
    data = fitting.fit_data_from_arrays(
        np.array([-180.0, -90.0, 0.0, 90.0, 179.9999999]),
        np.array([0.0, 1.0, 2.0, 3.0, 0.5]))
    order = fitting._fold_order(data, FitSettings(random_state=0))
    # -180 and 179.9999999 are one node at the key's resolution: same hash,
    # so they are adjacent and only their content (here the energy) orders
    # them -- which is what makes the order survive the reversal below
    pos = {int(i): k for k, i in enumerate(order)}
    assert abs(pos[0] - pos[4]) == 1
    # the reference SplitMix64 stream's first output for seed 0
    assert fitting._splitmix64(np.array([0], dtype=np.uint64))[0] == \
        np.uint64(0xE220A8397B1DCDAF)
    assert order.tolist() == PINNED_ORDER
    perm = np.array([4, 3, 2, 1, 0])
    again = fitting._fold_order(data.take(perm), FitSettings(random_state=0))
    assert perm[again].tolist() == order.tolist()


def test_duplicate_driven_angles_do_not_collapse_the_folds():
    """Points sharing a driven angle hash alike; they must still spread out.

    40 points on 4 driven angles (10 conformations each, different energies
    and spectator angles): every fold must get its share, and the split must
    still be a function of the points.
    """
    rng = np.random.default_rng(7)
    phi = np.repeat([-120.0, 0.0, 60.0, 150.0], 10)
    n = phi.size
    data = fitting.FitData(
        angles={"a": phi[:, None], "b": rng.uniform(-180, 180, (n, 2))},
        e_ref=rng.normal(size=n), e_mm=np.zeros(n), weights=np.ones(n),
        driven_keys=["a"], driven_angles=phi[:, None],
    )
    folds = fitting._fold_indices(data, FitSettings())
    assert sorted(len(t) for _tr, t in folds) == [8, 8, 8, 8, 8]
    want = [frozenset(map(float, data.e_ref[t])) for _tr, t in folds]
    perm = rng.permutation(n)
    shuffled = data.take(perm)
    got = [frozenset(map(float, shuffled.e_ref[t]))
           for _tr, t in fitting._fold_indices(shuffled, FitSettings())]
    assert got == want


def test_the_fallback_key_ignores_instance_order():
    """Without ``driven_angles`` the key is built from the angle blocks, and
    the order of instances inside a block (an atom-numbering artefact) must
    not reach it."""
    data = _synthetic()
    bare = replace(data, driven_angles=None)
    swapped = replace(bare, angles={
        "a-b-c-d": bare.angles["a-b-c-d"],
        "h-b-c-d": bare.angles["h-b-c-d"][:, ::-1].copy(),
    })
    s = FitSettings()
    assert np.array_equal(fitting._fold_order(bare, s),
                          fitting._fold_order(swapped, s))


def test_driven_angles_survive_take_and_preprocess():
    data = _synthetic(n=12)
    idx = [5, 1, 7]
    assert np.array_equal(data.take(idx).driven_angles,
                          data.driven_angles[idx])
    prepared = fitting.preprocess(data, FitSettings())
    assert prepared.driven_angles is not None
    assert prepared.driven_angles.shape == (12, 1)
    with pytest.raises(ValueError, match="driven_angles"):
        fitting.FitData(angles={"a": np.zeros((3, 1))}, e_ref=np.zeros(3),
                        e_mm=np.zeros(3), weights=np.ones(3),
                        driven_angles=np.zeros((4, 1)))


def test_the_synthetic_fit_is_identical_under_permutation():
    # named ..._is_bit_identical_... until 2026-12-10; see RTOL
    data = _synthetic()
    s = FitSettings(design_mode="shared")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = fitting.fit(data, s)
        perm = np.random.default_rng(1).permutation(data.n_points)
        moved = fitting.fit(data.take(perm), s)
    _assert_same_fit(base, moved, "synthetic")
    # per-point outputs follow the caller's order (a residual moves exactly as
    # its fitted value does, so both are scaled by the fitted surface)
    scale = np.max(np.abs(base.fitted))
    np.testing.assert_allclose(moved.residuals, base.residuals[perm],
                               atol=RTOL * scale, rtol=0)
    np.testing.assert_allclose(moved.fitted, base.fitted[perm],
                               atol=RTOL * scale, rtol=0)


# ==========================================================================
# 2. on the real grids: the shipped configuration, live
# ==========================================================================


@pytest.mark.parametrize("name", ["butane", "butanol", "acetanilide"])
@pytest.mark.parametrize("ridge_auto", [True, False],
                         ids=["shipped", "ridge_off"])
def test_the_shipped_fit_does_not_depend_on_the_row_order(name, ridge_auto):
    """Same terms, same lambda, same parameters, for every order.

    ``shipped`` is ``FitSettings()`` exactly -- ``shared``, greedy,
    ``ridge_auto=True`` -- through the same harness every published fit uses.
    """
    from benchmarks.validation import gtfit

    gt, sysinfo = _grid(name)
    s = FitSettings(ridge_auto=ridge_auto)
    rng = np.random.default_rng(12345)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
        for p in range(N_PERM):
            order = rng.permutation(int(gt.n_points))
            res, r = gtfit.consistent_full_grid_fit(
                gtfit.permute_grid(gt, order), sysinfo, settings=s)
            _assert_same_fit(base, res, f"{name} order {p}")
            assert r == pytest.approx(rmse, rel=RTOL)
            np.testing.assert_allclose(
                res.residuals, base.residuals[order],
                atol=RTOL * np.max(np.abs(base.fitted)), rtol=0)


def test_the_nominal_fit_does_not_depend_on_the_row_order():
    from benchmarks.validation import gtfit

    gt, _sysinfo = _grid("butanol")
    s = FitSettings(design_mode="nominal")
    rng = np.random.default_rng(12345)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base, _ = gtfit.full_grid_fit(gt, "nominal", "mm", settings=s)
        for p in range(N_PERM):
            order = rng.permutation(int(gt.n_points))
            res, _ = gtfit.full_grid_fit(gtfit.permute_grid(gt, order),
                                         "nominal", "mm", settings=s)
            _assert_same_fit(base, res, f"butanol nominal order {p}")


@pytest.mark.record_pin
def test_the_recorded_sweep_shows_invariance_and_the_old_lottery():
    """The committed measurement: keyed is flat on all five grids, positional
    (the superseded code, patched back in on the same orders) is not."""
    path = os.path.join(REPO, "reports", "data", "row_order_invariance.json")
    if not os.path.isfile(path):
        pytest.skip("run benchmarks/validation/row_order_invariance.py")
    with open(path) as fh:
        payload = json.load(fh)
    assert payload["permutations"] >= 10
    mols = payload["molecules"]
    assert set(mols) >= {"butane", "butanol", "ccssco", "acetanilide",
                         "glycol"}
    moved_somewhere = False
    for name, rec in mols.items():
        for config in ("shipped", "ridge_off"):
            k = rec["keyed"][config]["summary"]
            assert k["distinct_term_sets"] == 1, (name, config)
            assert len(k["distinct_lambdas"]) == 1, (name, config)
            assert k["rmse_full_grid"]["spread"] <= TOL, (name, config)
            assert k["max_abs_dpk_vs_stored_order"] is not None
            assert k["max_abs_dpk_vs_stored_order"] <= TOL, (name, config)
            pos = rec["positional"][config]["summary"]
            moved_somewhere |= pos["distinct_term_sets"] > 1
    assert moved_somewhere, "the positional control never moved"
    # the auditor's case: the old code picked lambda by row order
    acet = mols["acetanilide"]["positional"]["shipped"]["summary"]
    assert len(acet["distinct_lambdas"]) > 1


# ==========================================================================
# 3. a ridge that fails says so
# ==========================================================================


def _butanol_shared(**over):
    from benchmarks.validation import gtfit

    gt, sysinfo = _grid("butanol")
    s = FitSettings(**over)
    return gtfit, gt, sysinfo, s


def test_an_exhausted_ladder_is_a_runtime_warning_and_a_field():
    """1e-12 cannot tame butanol's shared fit, so the ladder is exhausted."""
    gtfit, gt, sysinfo, s = _butanol_shared(ridge_ladder=(1e-12,))
    with pytest.warns(RuntimeWarning, match="RIDGE FAILED"):
        res, _ = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
    assert res.ridge_failed is True
    assert res.ridge_used == 0.0
    assert res.cancellation_ratio > s.cancellation_warn
    msg = [m for m in res.warnings if "RIDGE FAILED" in m]
    assert len(msg) == 1
    # the documented sentence is kept verbatim, and the rung it tried named
    assert "ridge_auto could not make this fit integrable" in msg[0]
    assert "ridge=1e-12, reached" in msg[0]


def test_an_empty_ladder_fails_loudly_too():
    gtfit, gt, sysinfo, s = _butanol_shared(ridge_ladder=())
    with pytest.warns(RuntimeWarning, match="RIDGE FAILED"):
        res, _ = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
    assert res.ridge_failed is True
    assert any("no rung above the starting penalty" in m for m in res.warnings)


def test_a_ridge_that_works_is_not_reported_as_failed():
    gtfit, gt, sysinfo, s = _butanol_shared()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res, _ = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
    assert res.ridge_used > 0.0
    assert res.ridge_failed is False
    assert not any("RIDGE FAILED" in str(w.message) for w in caught)
    assert not any("RIDGE FAILED" in m for m in res.warnings)


def test_the_cli_prints_the_failure_and_records_it_in_run_json(
        tmp_path, capsys, monkeypatch):
    from parametrizani2 import cli

    _butanol_shared()  # skips when the grid is absent
    real = cli._fit_settings
    monkeypatch.setattr(
        cli, "_fit_settings",
        lambda args: replace(real(args), ridge_ladder=(1e-12,)))
    out = tmp_path / "run"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cli.main(["refit", "--ground-truth", "butanol", "--out",
                         str(out), "--no-plots", "--log-level", "ERROR"]) == 0
    printed = capsys.readouterr().out
    assert "RIDGE FAILED" in printed
    fit = json.loads((out / "run.json").read_text())["fit"]
    assert fit["ridge_failed"] is True
    assert fit["ridge_used"] == 0.0
    assert any("RIDGE FAILED" in w for w in fit["warnings"])
