"""Issues 5-9: energy reference, shared atom types, tied parameters, model
selection, export -- plus the ground-truth recovery tests and the
no-silent-failure guards.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.basis import nested_term_sequences
from parametrizani2.fitting import (
    amber_correction,
    amber_terms_from_coefficients,
    build_fit_data,
    cv_rmse,
    fit,
    fit_data_from_arrays,
    fit_surface,
    fit_v1_profile,
    fitted_energies,
    frcmod_dihe_lines,
    preprocess,
    rmse_relative,
    to_frcmod,
    training_rmse,
)
from parametrizani2.types import (
    DihedralSpec,
    FitSettings,
    SamplePoint,
    TorsionInstance,
)

from .conftest import parse_frcmod_dihe, synthetic_surface

NO_SEARCH = FitSettings(term_search="none")


# ==========================================================================
# ground-truth recovery (the headline test)
# ==========================================================================

TRUTH_1D = {"q1": {1: (0.75, -0.40), 3: (1.35, 0.20), 6: (-0.15, 0.05)}}
TRUTH_2D = {
    "q1": {1: (0.80, -0.30), 3: (1.40, 0.00)},
    "q2": {2: (-0.60, 0.25), 3: (0.90, 0.40), 4: (0.10, -0.05)},
}
TRUTH_3D = {
    "q1": {1: (0.50, 0.20), 3: (1.10, -0.10)},
    "q2": {2: (-0.35, 0.60), 6: (0.08, 0.02)},
    "q3": {1: (-0.90, 0.15), 2: (0.25, 0.30), 3: (0.45, -0.20)},
}


@pytest.mark.parametrize(
    "truth, n_points, seed",
    [(TRUTH_1D, 60, 1), (TRUTH_2D, 150, 2), (TRUTH_3D, 400, 3)],
    ids=["1d", "2d", "3d"],
)
def test_exact_recovery_without_noise(truth, n_points, seed, capsys):
    """Known parameters are recovered to ~1e-10 from a noiseless surface."""
    keys = list(truth)
    d = len(keys)
    rng = np.random.default_rng(seed)
    phis = rng.uniform(-180.0, 180.0, size=(n_points, d))
    constant = -23.7
    # a non-trivial MM side: the correction must not absorb it
    e_mm = 0.4 * np.cos(np.radians(phis[:, 0])) * np.cos(
        np.radians(phis[:, -1])
    ) + 1.3
    e_ref = e_mm + synthetic_surface(phis, truth, constant, keys)

    res = fit_surface(phis, e_ref, e_mm, keys=keys, settings=NO_SEARCH)

    worst = 0.0
    for key in keys:
        ps = res.parameter_sets[key]
        for n in res.term_sets[key]:
            a_exp, b_exp = truth[key].get(n, (0.0, 0.0))
            worst = max(worst, abs(ps.cos_coeffs[n] - a_exp))
            worst = max(worst, abs(ps.sin_coeffs[n] - b_exp))
    print(f"\n  d={d}: n={n_points}, params={res.n_params}, rank={res.rank}, "
          f"cond={res.condition_number:.4f}, rmse_train={res.rmse_train:.3e}, "
          f"max|coeff error|={worst:.3e}, |c0 error|="
          f"{abs(res.constant - constant):.3e}")
    assert worst < 1e-10
    assert abs(res.constant - constant) < 1e-10
    assert res.rmse_train < 1e-10
    assert not res.rank_deficient


@pytest.mark.parametrize(
    "truth, n_points, seed",
    [(TRUTH_1D, 200, 11), (TRUTH_2D, 400, 12), (TRUTH_3D, 900, 13)],
    ids=["1d", "2d", "3d"],
)
def test_recovery_with_noise(truth, n_points, seed, capsys):
    """With Gaussian noise the coefficients stay within the statistical error."""
    keys = list(truth)
    d = len(keys)
    rng = np.random.default_rng(seed)
    phis = rng.uniform(-180.0, 180.0, size=(n_points, d))
    sigma = 0.05
    e_mm = np.zeros(n_points)
    e_ref = synthetic_surface(phis, truth, 4.2, keys) + rng.normal(
        scale=sigma, size=n_points
    )
    res = fit_surface(phis, e_ref, e_mm, keys=keys, settings=NO_SEARCH)
    worst = max(
        max(
            abs(res.parameter_sets[k].cos_coeffs[n] - truth[k].get(n, (0.0, 0.0))[0]),
            abs(res.parameter_sets[k].sin_coeffs[n] - truth[k].get(n, (0.0, 0.0))[1]),
        )
        for k in keys
        for n in res.term_sets[k]
    )
    # the standard error of a Fourier coefficient is sigma*sqrt(2/n)
    tol = 6.0 * sigma * np.sqrt(2.0 / n_points)
    print(f"\n  d={d}: sigma={sigma}, max|coeff error|={worst:.4f}, tol={tol:.4f}, "
          f"rmse_train={res.rmse_train:.4f}")
    assert worst < tol
    assert res.rmse_train == pytest.approx(sigma, rel=0.3)


def test_recovery_on_a_grid_as_well_as_random_points():
    ax = np.arange(-180.0, 180.0, 15.0)
    g1, g2 = np.meshgrid(ax, ax, indexing="ij")
    phis = np.column_stack([g1.ravel(), g2.ravel()])
    e_ref = synthetic_surface(phis, TRUTH_2D, 0.0, list(TRUTH_2D))
    res = fit_surface(phis, e_ref, keys=list(TRUTH_2D), settings=NO_SEARCH)
    assert res.rmse_train < 1e-10
    assert res.n_points == phis.shape[0]  # a 15 deg grid has no wrap duplicates


# ==========================================================================
# issue 5: energy reference
# ==========================================================================


def test_constant_absorbs_any_offset_and_nothing_else_moves():
    rng = np.random.default_rng(21)
    phis = rng.uniform(-180, 180, size=(80, 2))
    keys = list(TRUTH_2D)
    e_mm = rng.normal(size=80)
    e_ref = e_mm + synthetic_surface(phis, TRUTH_2D, 0.0, keys)

    base = fit_surface(phis, e_ref, e_mm, keys=keys, settings=NO_SEARCH)
    shifted = fit_surface(phis, e_ref + 12345.0, e_mm, keys=keys, settings=NO_SEARCH)
    assert shifted.constant == pytest.approx(base.constant + 12345.0, abs=1e-6)
    for key in keys:
        for n in base.term_sets[key]:
            assert shifted.parameter_sets[key].cos_coeffs[n] == pytest.approx(
                base.parameter_sets[key].cos_coeffs[n], abs=1e-9
            )
            assert shifted.parameter_sets[key].sin_coeffs[n] == pytest.approx(
                base.parameter_sets[key].sin_coeffs[n], abs=1e-9
            )
    assert shifted.rmse_train == pytest.approx(base.rmse_train, abs=1e-9)


def test_moving_minimum_corrupts_the_v1_style_fit_but_not_ours(capsys):
    """Why min-shifting is wrong in an incremental loop (DESIGN 3.3).

    Truth: ``E = c0 + a*(1 + cos(2 phi))``.  Sample points that avoid the
    bottom of the well, then add one point closer to it.  The sampled minimum
    moves, so v1's shift moves, so the *target* of the fit changes for the
    points that were already there -- and a model without a free constant
    (v1's run 1) has to absorb the difference into its amplitude.
    """
    a_true, c0 = 3.0, -50.0
    # no sampled point is near the bottom of the well (phi = +-90)
    first = np.array([-150.0, -120.0, -60.0, -30.0, 30.0, 60.0])
    second = np.concatenate([first, [95.0]])  # much closer to the minimum
    truth = lambda p: c0 + a_true * (1.0 + np.cos(np.radians(2 * p)))

    v1_a = fit_v1_profile(first, truth(first), np.zeros_like(first), max_terms=1)
    v1_b = fit_v1_profile(second, truth(second), np.zeros_like(second), max_terms=1)
    shift_a = float(np.min(truth(first)))
    shift_b = float(np.min(truth(second)))
    print(f"\n  v1 min-shift: {shift_a:.4f} -> {shift_b:.4f} "
          f"(moves by {shift_b - shift_a:.4f} kcal/mol)")
    print(f"  v1 run-1 amplitude: {v1_a.best_coeffs[0]:.6f} -> "
          f"{v1_b.best_coeffs[0]:.6f} (truth {a_true})")
    assert abs(shift_b - shift_a) > 1.0
    assert abs(v1_a.best_coeffs[0] - v1_b.best_coeffs[0]) > 0.1

    ours_a = fit_surface(first, truth(first), settings=FitSettings(
        periodicities=(2,), term_search="none"))
    ours_b = fit_surface(second, truth(second), settings=FitSettings(
        periodicities=(2,), term_search="none"))
    print(f"  ours (global constant): a = {ours_a.parameter_sets['dih1'].cos_coeffs[2]:.10f}"
          f" -> {ours_b.parameter_sets['dih1'].cos_coeffs[2]:.10f} (truth {a_true})")
    assert ours_a.parameter_sets["dih1"].cos_coeffs[2] == pytest.approx(a_true, abs=1e-10)
    assert ours_b.parameter_sets["dih1"].cos_coeffs[2] == pytest.approx(a_true, abs=1e-10)
    assert ours_a.constant == pytest.approx(c0 + a_true, abs=1e-10)


def test_fit_minus_amber_is_a_constant(capsys):
    """E_fit - E_amber = c0 - sum(PK): a constant, nothing more."""
    rng = np.random.default_rng(22)
    phis = rng.uniform(-180, 180, size=(120, 2))
    keys = list(TRUTH_2D)
    e_ref = synthetic_surface(phis, TRUTH_2D, -9.5, keys)
    res = fit_surface(phis, e_ref, keys=keys, settings=NO_SEARCH)
    angles = {k: phis[:, i] for i, k in enumerate(keys)}
    e_fit = fitted_energies(res, angles)
    e_amber = amber_correction(res.parameter_sets, angles)
    diff = e_fit - e_amber
    sum_pk = sum(t.pk / t.idivf for ps in res.parameter_sets.values() for t in ps.terms)
    print(f"\n  c0 = {res.constant:.6f}, sum(PK) = {sum_pk:.6f}, "
          f"E_fit - E_amber: mean {diff.mean():.6f}, spread {np.ptp(diff):.3e}")
    assert np.ptp(diff) < 1e-10
    assert diff.mean() == pytest.approx(res.constant - sum_pk, abs=1e-9)
    assert rmse_relative(e_fit, e_amber) < 1e-10


# ==========================================================================
# issue 6: shared atom types
# ==========================================================================


def _shared_points(phis, instance_angles, e_mm, e_ref):
    points = []
    for i, phi in enumerate(phis):
        points.append(
            SamplePoint(
                point_id=i,
                target=(float(phi),),
                e_ref=float(e_ref[i]),
                e_mm=float(e_mm[i]),
                angles_mm=(float(phi),),
                angles_ref=(float(phi),),
                angles_instances={
                    j: float(a[i]) for j, a in enumerate(instance_angles)
                },
                ok=True,
            )
        )
    return points


def test_shared_mode_recovers_per_instance_parameters(capsys):
    """The physically correct basis: sum over every instance of the quartet.

    Three torsions share one type quartet.  The reference energy is the sum
    of the *same* series evaluated on all three.  ``shared`` recovers the
    per-instance parameters exactly.  ``nominal`` (v1 / rotprof.py) fits the
    *surface* just as well -- the summed column is still a cos/sin pair in the
    driven angle -- but its parameters are wrong by construction: applied to
    all three instances, as the force field will apply them, they give a
    different energy.
    """
    rng = np.random.default_rng(31)
    n = 120
    phi = rng.uniform(-180, 180, size=n)
    inst = [phi, phi + 100.0, phi - 55.0]  # rigidly coupled, still not symmetric
    coeffs = {3: (1.2, -0.4), 1: (0.5, 0.3)}
    e_mm = np.zeros(n)
    e_ref = np.full(n, -4.0)
    for ang in inst:
        for p, (a, b) in coeffs.items():
            e_ref += a * np.cos(np.radians(p * ang)) + b * np.sin(np.radians(p * ang))

    key = "c3-c3-c3-c3"
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"), name="driven")]
    instances = [
        TorsionInstance((0, 1, 2, 3), key, is_driven=True),
        TorsionInstance((0, 1, 2, 4), key),
        TorsionInstance((0, 1, 2, 5), key),
    ]
    points = _shared_points(phi, inst, e_mm, e_ref)

    shared = fit(
        build_fit_data(points, specs, instances, FitSettings(design_mode="shared")),
        FitSettings(design_mode="shared", periodicities=(1, 3), term_search="none"),
    )
    nominal = fit(
        build_fit_data(points, specs, None, FitSettings(design_mode="nominal")),
        FitSettings(design_mode="nominal", periodicities=(1, 3), term_search="none"),
    )
    ps_shared = shared.parameter_sets[key]
    ps_nominal = nominal.parameter_sets[key]
    print(f"\n  shared  rmse={shared.rmse_train:.3e}  "
          f"a3={ps_shared.cos_coeffs[3]:.10f} (truth 1.2)")
    print(f"  nominal rmse={nominal.rmse_train:.3e}  "
          f"a3={ps_nominal.cos_coeffs[3]:.10f} (truth 1.2)")
    assert shared.rmse_train < 1e-10
    for p, (a, b) in coeffs.items():
        assert ps_shared.cos_coeffs[p] == pytest.approx(a, abs=1e-10)
        assert ps_shared.sin_coeffs[p] == pytest.approx(b, abs=1e-10)

    # both reproduce the surface, but only `shared` gives transferable params
    angles_all = {key: np.column_stack(inst)}
    assert rmse_relative(
        amber_correction(shared.parameter_sets, angles_all), e_ref
    ) < 1e-10
    err_nominal = rmse_relative(
        amber_correction(nominal.parameter_sets, angles_all), e_ref
    )
    print(f"  nominal parameters applied to all 3 instances: "
          f"relative RMSE {err_nominal:.4f} kcal/mol")
    assert err_nominal > 1.0


def test_nominal_mode_cannot_fit_a_relaxing_instance(capsys):
    """When a shared torsion does not move rigidly, ``nominal`` cannot fit.

    This is the realistic case: the extra instance's angle is a non-linear
    function of the driven one (geometry relaxation), so its contribution is
    not a cos/sin pair in the driven angle at all.
    """
    rng = np.random.default_rng(32)
    n = 160
    phi = rng.uniform(-180, 180, size=n)
    moved = phi + 25.0 * np.sin(np.radians(2 * phi))  # relaxes non-linearly
    inst = [phi, moved]
    e_mm = np.zeros(n)
    e_ref = np.zeros(n)
    for ang in inst:
        e_ref += 1.5 * np.cos(np.radians(3 * ang)) - 0.3 * np.sin(np.radians(ang))

    key = "c3-c3-c3-c3"
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    instances = [
        TorsionInstance((0, 1, 2, 3), key, is_driven=True),
        TorsionInstance((0, 1, 2, 4), key),
    ]
    points = _shared_points(phi, inst, e_mm, e_ref)
    st = FitSettings(periodicities=(1, 3), term_search="none")
    shared = fit(
        build_fit_data(points, specs, instances, FitSettings(design_mode="shared")),
        st,
    )
    nominal = fit(
        build_fit_data(points, specs, None, FitSettings(design_mode="nominal")),
        FitSettings(design_mode="nominal", periodicities=(1, 3), term_search="none"),
    )
    print(f"\n  relaxing instance: shared rmse={shared.rmse_train:.3e}, "
          f"nominal rmse={nominal.rmse_train:.4f}")
    assert shared.rmse_train < 1e-10
    assert nominal.rmse_train > 0.1


def test_angle_source_selects_the_geometry():
    """``angle_source`` picks mm (default), ref or target angles."""
    phi_target = np.array([0.0, 30.0, 60.0, 90.0])
    phi_mm = phi_target + 2.0
    phi_ref = phi_target - 3.0
    points = [
        SamplePoint(
            point_id=i,
            target=(float(phi_target[i]),),
            e_ref=1.0 * i,
            e_mm=0.0,
            angles_mm=(float(phi_mm[i]),),
            angles_ref=(float(phi_ref[i]),),
            ok=True,
        )
        for i in range(4)
    ]
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    for source, expected in (
        ("mm", phi_mm),
        ("ref", phi_ref),
        ("target", phi_target),
    ):
        data = build_fit_data(
            points, specs, None,
            FitSettings(design_mode="nominal", angle_source=source),
        )
        got = data.angles["c3-c3-c3-c3"][:, 0]
        assert np.allclose(got, expected), source


def test_shared_mode_requires_instances():
    points = [SamplePoint(point_id=0, target=(0.0,), e_ref=0.0, e_mm=0.0, ok=True)]
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    with pytest.raises(ValueError, match="needs the TorsionInstance list"):
        build_fit_data(points, specs, None, FitSettings(design_mode="shared"))


def test_driven_dihedral_must_appear_in_the_instance_list():
    points = [SamplePoint(point_id=0, target=(0.0,), e_ref=0.0, e_mm=0.0, ok=True)]
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    instances = [TorsionInstance((4, 5, 6, 7), "oh-c3-c3-oh")]
    with pytest.raises(ValueError, match="no TorsionInstance"):
        build_fit_data(points, specs, instances, FitSettings(design_mode="shared"))


# ==========================================================================
# issue 7: tied parameters
# ==========================================================================


def test_quartet_key_is_reversal_invariant():
    a = DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "oh"))
    b = DihedralSpec((7, 6, 5, 4), ("oh", "c3", "c3", "c3"))
    assert a.quartet_key == b.quartet_key


def test_tied_dihedrals_are_one_parameter_set(capsys):
    """Two fitted dihedrals with the same quartet share one column group."""
    rng = np.random.default_rng(41)
    n = 200
    phis = rng.uniform(-180, 180, size=(n, 2))
    coeffs = {3: (1.1, -0.25), 1: (0.4, 0.6)}
    e_ref = np.full(n, 2.5)
    for i in range(2):
        for p, (a, b) in coeffs.items():
            e_ref += a * np.cos(np.radians(p * phis[:, i]))
            e_ref += b * np.sin(np.radians(p * phis[:, i]))

    specs = [
        DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "oh"), name="t1"),
        DihedralSpec((9, 8, 7, 6), ("oh", "c3", "c3", "c3"), name="t2"),
    ]
    key = specs[0].quartet_key
    points = [
        SamplePoint(
            point_id=i,
            target=tuple(phis[i]),
            e_ref=float(e_ref[i]),
            e_mm=0.0,
            angles_mm=tuple(phis[i]),
            ok=True,
        )
        for i in range(n)
    ]
    data = build_fit_data(points, specs, None, FitSettings(design_mode="nominal"))
    assert list(data.angles) == [key]
    assert data.angles[key].shape == (n, 2)

    res = fit(data, FitSettings(design_mode="nominal", term_search="none"), specs=specs)
    print(f"\n  tied: {len(res.parameter_sets)} parameter set, "
          f"n_params={res.n_params} (untied would be 21), "
          f"rmse={res.rmse_train:.3e}")
    assert len(res.parameter_sets) == 1
    assert res.n_params == 1 + 2 * 5  # one constant + 5 periodicities x cos/sin
    assert res.rmse_train < 1e-10
    ps = res.parameter_sets[key]
    for p, (a, b) in coeffs.items():
        assert ps.cos_coeffs[p] == pytest.approx(a, abs=1e-10)
        assert ps.sin_coeffs[p] == pytest.approx(b, abs=1e-10)
    assert res.parameter_sets[key].atom_types == ("c3", "c3", "c3", "oh")

    untied = fit_surface(
        phis, e_ref, keys=["a", "b"], settings=NO_SEARCH
    )
    assert untied.n_params == 21


# ==========================================================================
# issue 8: model selection by cross-validation
# ==========================================================================


def test_cv_picks_a_smaller_term_set_than_training_rmse(capsys):
    """Training RMSE always takes the largest model; CV does not."""
    rng = np.random.default_rng(51)
    n = 60
    phi = rng.uniform(-180, 180, size=n)
    e_ref = 1.5 * np.cos(np.radians(3 * phi)) - 0.5 * np.sin(np.radians(phi)) + 7.0
    e_ref = e_ref + rng.normal(scale=0.35, size=n)
    data = fit_data_from_arrays(phi, e_ref, keys=["q"])
    settings = FitSettings()
    prepared = preprocess(data, settings)

    ladder = nested_term_sequences(settings.periodicities)
    rows = []
    for level in ladder:
        rows.append(
            (
                level,
                training_rmse(prepared, {"q": level}, settings),
                cv_rmse(prepared, {"q": level}, settings),
            )
        )
    print("\n  term set                train RMSE   5-fold CV RMSE")
    for level, tr, cv in rows:
        print(f"  {str(level):<22s} {tr:10.5f}   {cv:10.5f}")

    train_best = min(rows, key=lambda r: r[1])[0]
    cv_best = min(rows, key=lambda r: r[2])[0]
    assert train_best == ladder[-1], "training RMSE always wants the biggest model"
    assert len(cv_best) < len(train_best)
    cv_best_score = min(r[2] for r in rows)

    # the default path (forward stepwise + 5-fold CV) is not restricted to the
    # ladder, so it can do better than the best ladder level -- but it must
    # still refuse the full basis that training RMSE would have taken
    res = fit(data, settings)
    print(f"  selected by fit(): {tuple(res.term_sets['q'])}, "
          f"rmse_cv={res.rmse_cv:.5f}, rmse_train={res.rmse_train:.5f}")
    assert len(res.term_sets["q"]) < len(train_best)
    assert res.rmse_cv <= cv_best_score + 1e-12
    assert res.rmse_train > min(r[1] for r in rows)
    assert set(res.term_sets["q"]) >= {3}, "the 3-fold term must survive"


def test_cv_is_deterministic_for_a_fixed_seed():
    rng = np.random.default_rng(52)
    phi = rng.uniform(-180, 180, size=50)
    e = np.cos(np.radians(3 * phi)) + rng.normal(scale=0.1, size=50)
    data = fit_data_from_arrays(phi, e, keys=["q"])
    prepared = preprocess(data, FitSettings())
    a = cv_rmse(prepared, {"q": (1, 3)}, FitSettings(random_state=0))
    b = cv_rmse(prepared, {"q": (1, 3)}, FitSettings(random_state=0))
    c = cv_rmse(prepared, {"q": (1, 3)}, FitSettings(random_state=1))
    assert a == b
    assert a != c


def test_search_modes_agree_on_a_clean_surface(capsys):
    """``ladder`` and ``exhaustive`` search the same space; ``greedy`` more."""
    rng = np.random.default_rng(53)
    phis = rng.uniform(-180, 180, size=(200, 2))
    keys = ["q1", "q2"]
    e = synthetic_surface(
        phis, {"q1": {3: (1.0, 0.0)}, "q2": {1: (0.7, 0.2)}}, 0.0, keys
    ) + rng.normal(scale=0.02, size=200)
    data = fit_data_from_arrays(phis, e, keys=keys)
    ladder = fit(data, FitSettings(term_search="ladder"))
    exhaustive = fit(data, FitSettings(term_search="exhaustive"))
    greedy = fit(data, FitSettings(term_search="greedy"))
    for name, res in (("ladder", ladder), ("exhaustive", exhaustive),
                      ("greedy", greedy)):
        print(f"\n  {name:<11s} terms={ {k: tuple(v) for k, v in res.term_sets.items()} } "
              f"cv={res.rmse_cv:.6f} params={res.n_params}")
    assert len(exhaustive.selection_trace) == 25  # 5 ladder levels, 2 quartets
    assert 3 in greedy.term_sets["q1"]
    assert 1 in greedy.term_sets["q2"]
    # all three land on the same CV score, within the tolerance that decides
    # whether a parameter is worth adding; the forward search gets there with
    # the fewest parameters
    scores = [ladder.rmse_cv, exhaustive.rmse_cv, greedy.rmse_cv]
    assert max(scores) - min(scores) < 2 * FitSettings().cv_tol
    assert greedy.n_params <= ladder.n_params


def test_ladder_search_can_stall_where_forward_stepwise_does_not(capsys):
    """The documented weakness of the pre-ordered ladder.

    A clean 3-fold profile with an n=2 component: the ladder's second rung
    adds n=1, which buys nothing, so the climb stops at ``(3,)`` and never
    reaches n=2.  Forward stepwise adds n=2 directly.
    """
    rng = np.random.default_rng(57)
    phi = rng.uniform(-180, 180, size=90)
    e = 2.0 * np.cos(np.radians(3 * phi)) + 0.8 * np.cos(np.radians(2 * phi))
    data = fit_data_from_arrays(phi, e + rng.normal(scale=0.01, size=90), keys=["q"])
    ladder = fit(data, FitSettings(term_search="ladder"))
    greedy = fit(data, FitSettings(term_search="greedy"))
    print(f"\n  ladder: terms={tuple(ladder.term_sets['q'])} "
          f"cv={ladder.rmse_cv:.6f}")
    print(f"  greedy: terms={tuple(greedy.term_sets['q'])} "
          f"cv={greedy.rmse_cv:.6f}")
    assert tuple(ladder.term_sets["q"]) == (3,)
    assert set(greedy.term_sets["q"]) == {2, 3}
    assert greedy.rmse_cv < ladder.rmse_cv / 10


def test_cv_rejects_underdetermined_candidates():
    rng = np.random.default_rng(54)
    phi = rng.uniform(-180, 180, size=8)
    e = np.cos(np.radians(3 * phi))
    data = fit_data_from_arrays(phi, e, keys=["q"])
    prepared = preprocess(data, FitSettings())
    # 1 + 2*5 = 11 parameters, 8 points: no fold can determine them
    assert cv_rmse(prepared, {"q": (1, 2, 3, 4, 6)}, FitSettings()) == float("inf")


def test_fixed_model_selection_skips_the_search():
    rng = np.random.default_rng(55)
    phi = rng.uniform(-180, 180, size=80)
    e = np.cos(np.radians(3 * phi))
    res = fit(fit_data_from_arrays(phi, e, keys=["q"]),
              FitSettings(model_selection="fixed"))
    assert tuple(res.term_sets["q"]) == (1, 2, 3, 4, 6)
    assert res.rmse_cv is None
    assert len(res.selection_trace) == 1


def test_holdout_model_selection_runs():
    rng = np.random.default_rng(56)
    phi = rng.uniform(-180, 180, size=120)
    e = np.cos(np.radians(3 * phi)) + rng.normal(scale=0.2, size=120)
    res = fit(fit_data_from_arrays(phi, e, keys=["q"]),
              FitSettings(model_selection="holdout"))
    assert res.rmse_cv is not None and np.isfinite(res.rmse_cv)


def test_unknown_search_and_selection_raise():
    phi = np.linspace(-180, 170, 40)
    data = fit_data_from_arrays(phi, np.cos(np.radians(phi)), keys=["q"])
    with pytest.raises(ValueError, match="term_search"):
        fit(data, FitSettings(term_search="genetic"))
    with pytest.raises(ValueError, match="model_selection"):
        fit(data, FitSettings(model_selection="aic"))


# ==========================================================================
# issue 9: export
# ==========================================================================


def test_amber_terms_fold_cos_sin_into_positive_pk():
    terms = amber_terms_from_coefficients({3: -1.0}, {3: 1.0})
    assert len(terms) == 1
    t = terms[0]
    assert t.pk == pytest.approx(np.sqrt(2.0))
    assert t.phase == pytest.approx(135.0)
    phi = np.linspace(-180, 180, 37)
    direct = -np.cos(np.radians(3 * phi)) + np.sin(np.radians(3 * phi))
    folded = t.pk * np.cos(np.radians(t.periodicity * phi - t.phase))
    assert np.allclose(direct, folded)


def test_amber_terms_drop_negligible_amplitudes():
    terms = amber_terms_from_coefficients({1: 1e-14, 3: 1.0}, {})
    assert [t.periodicity for t in terms] == [3]


def test_amber_terms_reject_zero_periodicity():
    with pytest.raises(ValueError, match="not a legal AMBER torsion term"):
        amber_terms_from_coefficients({0: 1.0}, {})


def test_frcmod_round_trip(capsys):
    """Export, re-read, re-evaluate: identical up to a constant."""
    rng = np.random.default_rng(61)
    phis = rng.uniform(-180, 180, size=(150, 2))
    keys = ["c3-c3-c3-c3", "c3-c3-c3-oh"]
    truth = {keys[0]: {3: (1.3, 0.2)}, keys[1]: {1: (0.6, -0.4), 3: (0.8, 0.1)}}
    e_mm = rng.normal(size=150)
    e_ref = e_mm + synthetic_surface(phis, truth, 11.0, keys)
    res = fit_surface(
        phis, e_ref, e_mm, keys=keys,
        atom_types={keys[0]: ("c3", "c3", "c3", "c3"),
                    keys[1]: ("c3", "c3", "c3", "oh")},
        settings=NO_SEARCH,
    )
    text = to_frcmod(res)
    print("\n" + text)
    parsed = parse_frcmod_dihe(text)
    assert parsed, "no DIHE lines were written"

    by_type = {}
    for types, idivf, pk, phase, pn in parsed:
        assert pk >= 0.0, "PK must be positive by construction"
        by_type.setdefault(types, []).append((idivf, pk, phase, pn))
    for types, rows in by_type.items():
        for idivf, pk, phase, pn in rows[:-1]:
            assert pn < 0, "AMBER needs a negative PN on every term but the last"
        assert rows[-1][3] > 0

    angles = {k: phis[:, i] for i, k in enumerate(keys)}
    e_frcmod = np.zeros(phis.shape[0])
    type_to_key = {"c3-c3-c3-c3": keys[0], "c3-c3-c3-oh": keys[1]}
    for types, idivf, pk, phase, pn in parsed:
        phi = angles[type_to_key[types]]
        e_frcmod += (pk / idivf) * (
            1.0 + np.cos(np.radians(abs(pn) * phi - phase))
        )
    e_fit = fitted_energies(res, angles)
    err = rmse_relative(e_fit, e_frcmod)
    print(f"  relative RMSE(E_fit, E_frcmod) = {err:.3e} kcal/mol "
          f"(absolute offset {np.mean(e_fit - e_frcmod):.6f})")
    # the only error is the decimal precision of the frcmod text itself
    assert err < 1e-6
    assert abs(np.mean(e_fit - e_frcmod)) > 1e-3, "they differ by a real constant"
    # the same round trip through the FitTerm objects is exact
    assert rmse_relative(e_fit, amber_correction(res.parameter_sets, angles)) < 1e-12


def test_frcmod_mentions_the_unexportable_constant():
    phi = np.linspace(-180, 170, 24)
    e = 2.0 + np.cos(np.radians(3 * phi))
    res = fit_surface(phi, e, settings=FitSettings(periodicities=(3,), term_search="none"))
    text = to_frcmod(res)
    assert "NOT exportable" in text.splitlines()[0]
    assert "c0" in text.splitlines()[0]


def test_symmetric_phase_mode_gives_phases_of_0_or_180():
    rng = np.random.default_rng(62)
    phi = rng.uniform(-180, 180, size=100)
    e = 1.4 * np.cos(np.radians(3 * phi)) - 0.7 * np.cos(np.radians(phi))
    res = fit_surface(
        phi, e,
        settings=FitSettings(phase_mode="symmetric", periodicities=(1, 3),
                             term_search="none"),
    )
    assert res.n_params == 1 + 2  # constant + one cos column per periodicity
    assert res.rmse_train < 1e-10
    phases = sorted(t.phase for t in res.parameter_sets["dih1"].terms)
    for p in phases:
        assert min(abs(p - 0.0), abs(p - 180.0), abs(p - 360.0)) < 1e-9
    assert all(t.pk > 0 for t in res.parameter_sets["dih1"].terms)


def test_idivf_is_written_through():
    phi = np.linspace(-180, 170, 24)
    e = np.cos(np.radians(3 * phi))
    res = fit_surface(
        phi, e, settings=FitSettings(periodicities=(3,), term_search="none", idivf=3)
    )
    term = res.parameter_sets["dih1"].terms[0]
    assert term.idivf == 3
    assert term.pk / term.idivf == pytest.approx(1.0, abs=1e-9)
    lines = frcmod_dihe_lines(res.parameter_sets)
    assert lines[0][11:].split()[0] == "3"


def test_parameter_set_energy_matches_amber_correction():
    phi = np.linspace(-180, 170, 24)
    e = 3.0 + 1.1 * np.cos(np.radians(3 * phi)) + 0.4 * np.sin(np.radians(phi))
    res = fit_surface(phi, e, settings=FitSettings(periodicities=(1, 3), term_search="none"))
    ps = res.parameter_sets["dih1"]
    assert np.allclose(ps.energy(phi), amber_correction(res.parameter_sets, {"dih1": phi}))


# ==========================================================================
# no silent failures
# ==========================================================================


def test_nan_energy_raises():
    phi = np.linspace(-180, 170, 24)
    e = np.cos(np.radians(phi))
    e[3] = np.nan
    with pytest.raises(ValueError, match="e_ref contains non-finite"):
        fit_surface(phi, e, settings=NO_SEARCH)


def test_nan_angle_raises():
    phi = np.linspace(-180, 170, 24)
    phi[2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fit_surface(phi, np.zeros(24), settings=NO_SEARCH)


def test_nan_mm_energy_raises():
    phi = np.linspace(-180, 170, 24)
    mm = np.zeros(24)
    mm[0] = np.inf
    with pytest.raises(ValueError, match="e_mm contains non-finite"):
        fit_surface(phi, np.zeros(24), mm, settings=NO_SEARCH)


def test_failed_points_are_excluded_and_counted():
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    points = [
        SamplePoint(point_id=0, target=(0.0,), e_ref=1.0, e_mm=0.0,
                    angles_mm=(0.0,), ok=True),
        SamplePoint(point_id=1, target=(30.0,), ok=False, reason="opt did not converge"),
        SamplePoint(point_id=2, target=(60.0,), e_ref=None, e_mm=0.0,
                    angles_mm=(60.0,), ok=True),
        SamplePoint(point_id=3, target=(90.0,), e_ref=float("nan"), e_mm=0.0,
                    angles_mm=(90.0,), ok=True),
        SamplePoint(point_id=4, target=(120.0,), e_ref=2.0, e_mm=0.0, ok=True),
        SamplePoint(point_id=5, target=(150.0,), e_ref=3.0, e_mm=0.0,
                    angles_mm=(150.0,), ok=True),
    ]
    data = build_fit_data(points, specs, None, FitSettings(design_mode="nominal"))
    assert data.n_points == 3  # ids 0, 4 (falls back to target), 5
    assert data.n_dropped["not ok: opt did not converge"] == 1
    assert data.n_dropped["missing energy"] == 1
    assert data.n_dropped["non-finite energy"] == 1
    assert data.notes


def test_a_model_with_no_terms_at_all_is_loud():
    """Two points cannot support any torsion term; that must not be silent."""
    data = fit_data_from_arrays(np.array([0.0, 90.0]), np.array([1.0, 2.0]), keys=["q"])
    with pytest.warns(RuntimeWarning, match="NO torsion terms"):
        res = fit(data, FitSettings())
    assert res.term_sets["q"] == []
    assert res.parameter_sets["q"].terms == []
    assert any("NO torsion terms" in w for w in res.warnings)
    assert "DIHE" in to_frcmod(res)  # a valid, empty frcmod


def test_all_points_failed_raises():
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    points = [SamplePoint(point_id=0, target=(0.0,), ok=False, reason="boom")]
    with pytest.raises(ValueError, match="no usable points"):
        build_fit_data(points, specs, None, FitSettings(design_mode="nominal"))


def test_empty_data_raises():
    with pytest.raises(ValueError, match="no points to fit"):
        preprocess(
            fit_data_from_arrays(np.zeros((0, 1)), np.zeros(0)), FitSettings()
        )


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="e_mm has"):
        fit_data_from_arrays(np.zeros((4, 1)), np.zeros(4), np.zeros(3))


def test_bad_design_mode_and_angle_source_raise():
    specs = [DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"))]
    points = [SamplePoint(point_id=0, target=(0.0,), e_ref=0.0, e_mm=0.0, ok=True)]
    with pytest.raises(ValueError, match="design_mode"):
        build_fit_data(points, specs, None, FitSettings(design_mode="clever"))
    with pytest.raises(ValueError, match="angle_source"):
        build_fit_data(points, specs, None, FitSettings(angle_source="qm"))


def test_fit_records_its_settings_and_warnings():
    phi = np.linspace(-180, 170, 24)
    e = np.cos(np.radians(3 * phi))
    res = fit_surface(phi, e, settings=NO_SEARCH)
    assert res.settings is not None
    assert res.settings.basis == "gaff"
    assert res.settings.phase_mode == "asymmetric"
    assert res.settings.n_folds == 5
    assert res.settings.dedup_tol_deg == 1e-6
    assert isinstance(res.warnings, list)
    assert res.n_points == 24
