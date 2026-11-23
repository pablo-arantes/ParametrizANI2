"""Issues 1-4 and 10: collinearity, duplicates, numerics, periodic
duplicates and weights.

Most of these tests print the numbers quoted in
``reports/fitting_validation.md``; run with ``-s`` to see them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from parametrizani2.basis import (
    ROTPROF_RUN_SEQUENCES,
    V1_MULTIPLICITIES,
    V1_PHASE_OFFSETS,
    V1_RUN_SEQUENCES,
    TorsionBasis,
    legacy_design_matrix,
)
from parametrizani2.fitting import (
    fit_data_from_arrays,
    fit_surface,
    fit_v1_profile,
    legacy_rotprof_fit,
    preprocess,
    solve_lls,
)
from parametrizani2.types import FitSettings


def grid(d: int, step: float) -> np.ndarray:
    ax = np.arange(-180.0, 180.0, step)
    return np.array(list(itertools.product(*[ax] * d)))


def scaled_cond(A: np.ndarray) -> float:
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0] = 1.0
    sv = np.linalg.svd(A / norms, compute_uv=False)
    return float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")


# ==========================================================================
# issue 1: collinearity of the (1 + cos) basis
# ==========================================================================


def test_legacy_rank_table(capsys):
    """Rank of rotprof.py's design matrix for d = 1, 2, 3.

    Verdict (printed as a table):

    * ``mult0='all'`` (a mult-0 term on every dihedral) is **exactly
      singular** with a rank deficit of exactly ``d - 1``: the mult-0 columns
      are all the constant 2.
    * ``mult0='first'`` -- what ``rotprof.py`` actually ships -- is full rank
      and, on an adequately sampled grid, *well* conditioned (cond ~ 10-30).
      So the shipped configuration is not numerically broken; it is
      *asymmetric and arbitrary* (dihedral 1 owns the offset) and it breaks
      the moment anyone enables the term elsewhere.
    * ``mult0='none'`` (rotprof_new.py) is full rank too, but then no column
      can represent a constant, so the energy offset is unfittable.
    """
    rows = []
    for d in (1, 2, 3):
        P = grid(d, 30.0)
        for rule in ("first", "all", "none"):
            A, labels = legacy_design_matrix(
                P, ROTPROF_RUN_SEQUENCES[-1], mult0_rule=rule
            )
            rank = int(np.linalg.matrix_rank(A))
            rows.append((d, rule, A.shape[1], rank, A.shape[1] - rank, scaled_cond(A)))

    print("\n  d  mult0   ncol rank deficit  cond(scaled)")
    for d, rule, ncol, rank, deficit, cond in rows:
        print(f"  {d}  {rule:<6s} {ncol:5d} {rank:4d} {deficit:6d}  {cond:.4e}")

    by = {(d, rule): (ncol, rank, deficit, cond) for d, rule, ncol, rank, deficit, cond in rows}
    for d in (1, 2, 3):
        assert by[(d, "all")][2] == d - 1, f"d={d}: mult-0 everywhere must lose d-1 ranks"
        assert by[(d, "first")][2] == 0
        assert by[(d, "none")][2] == 0
        assert by[(d, "first")][3] < 1e2, "the shipped configuration is well conditioned"
    assert by[(2, "all")][3] > 1e12, "the singular configuration must look singular"


def test_mult0_everywhere_is_singular_and_reported():
    """The exactly-singular configuration must warn and name the culprit."""
    P = grid(2, 30.0)
    A, labels = legacy_design_matrix(P, (0, 3, 5), mult0_rule="all")
    y = np.sin(np.radians(P[:, 0])) + np.cos(np.radians(3 * P[:, 1]))
    with pytest.warns(RuntimeWarning, match="rank deficient"):
        sol = solve_lls(A, y, labels=labels, quiet=False)
    assert sol.rank_deficient
    assert sol.rank == A.shape[1] - 1
    assert any("n=0" in lab for lab in sol.dependent_labels), sol.dependent_labels


def test_global_constant_basis_is_full_rank_for_all_d():
    """The fix: one constant column, full rank and well conditioned up to d=3.

    The grid step is 15 deg, the package default: see
    ``test_thirty_degree_grid_cannot_determine_the_n6_phase`` for why 30 deg
    is *not* enough for the gaff basis.
    """
    for d in (1, 2, 3):
        P = grid(d, 15.0) if d < 3 else grid(d, 20.0)
        basis = TorsionBasis.fourier({f"q{i}": (1, 2, 3, 4, 6) for i in range(d)})
        A = basis.design_matrix({f"q{i}": P[:, i] for i in range(d)})
        assert np.linalg.matrix_rank(A) == A.shape[1], d
        assert scaled_cond(A) < 10.0


def test_thirty_degree_grid_cannot_determine_the_n6_phase(capsys):
    """A 30 deg grid has 12 nodes per turn: exactly Nyquist for n = 6.

    ``sin(6 phi) == 0`` at every multiple of 30 deg, so the n=6 *phase* is
    unidentifiable and the design matrix loses exactly one rank per parameter
    set.  The engine reports it (zero column + rank deficiency) instead of
    returning an arbitrary phase.  This is why the sampling default is a
    15 deg grid (24 nodes), and it is a constraint on any reference data
    sampled more coarsely.
    """
    P = grid(1, 30.0)
    basis = TorsionBasis.fourier({"q": (1, 2, 3, 4, 6)})
    A = basis.design_matrix({"q": P[:, 0]})
    j = basis.labels.index("q|sin n=6")
    print(f"\n  30 deg grid: sin(6 phi) column = {A[:, j]}")
    assert np.max(np.abs(A[:, j])) < 1e-15
    assert np.linalg.matrix_rank(A) == A.shape[1] - 1
    y = np.cos(np.radians(3 * P[:, 0]))
    with pytest.warns(RuntimeWarning, match="numerically zero"):
        sol = solve_lls(A, y, labels=basis.labels)
    assert sol.coeffs[j] == 0.0, "a zero column must not get a coefficient"
    assert sol.rank_deficient


def test_global_constant_basis_conditioning_on_sparse_random_points():
    """The n-D use case: sparse random points, not a grid.

    This is where the legacy basis actually hurts: with 4*d*nmax random
    points the column-scaled condition number of the legacy matrix is an
    order of magnitude worse than with one global constant and cos/sin
    columns.
    """
    rng = np.random.default_rng(0)
    print("\n   d   npts  cond(legacy mult0=first)  cond(global const + cos/sin)")
    for d in (1, 2, 3):
        n = 4 * d * 5
        P = rng.uniform(-180, 180, size=(n, d))
        A_old, _ = legacy_design_matrix(P, ROTPROF_RUN_SEQUENCES[-1], mult0_rule="first")
        basis = TorsionBasis.fourier({f"q{i}": (1, 2, 3, 4, 6) for i in range(d)})
        A_new = basis.design_matrix({f"q{i}": P[:, i] for i in range(d)})
        c_old, c_new = scaled_cond(A_old), scaled_cond(A_new)
        print(f"  {d:2d} {n:5d}   {c_old:>22.4f}  {c_new:>28.4f}")
        assert c_new < c_old


# ==========================================================================
# issue 2: duplicate columns
# ==========================================================================


def test_forced_duplicate_columns_collapse_the_rank():
    """If the duplicate hazard is forced live, the matrix loses rank."""
    mult = (3, 3)
    offsets = (0.0, 120.0)
    with pytest.raises(ValueError, match="identical columns"):
        TorsionBasis.legacy(
            ["q"], (0, 1), multiplicities=mult, offsets=offsets,
            phase_shifts=(1, 1), convention="rotprof",
        )
    basis = TorsionBasis.legacy(
        ["q"], (0, 1), multiplicities=mult, offsets=offsets,
        phase_shifts=(1, 1), convention="rotprof",
        allow_duplicate_columns=True,
    )
    P = grid(1, 15.0)
    A = basis.design_matrix({"q": P[:, 0]})
    y = np.cos(np.radians(3 * P[:, 0]))
    with pytest.warns(RuntimeWarning, match="rank deficient"):
        sol = solve_lls(A, y, labels=basis.labels)
    assert sol.rank == 1
    assert sol.n_columns == 2


# ==========================================================================
# issue 3: numerics
# ==========================================================================


def _rotprof_coeffs(module, phis, ref, mm, sequence, d, weights=None):
    """Run rotprof.py's own fit_dihedrals and flatten its coefficients."""
    basis_params = []
    for i in range(d):
        active = [0] * len(V1_MULTIPLICITIES)
        for idx in sequence:
            if idx == 0 and i > 0:
                continue  # rotprof.py's rule: mult-0 on the first dihedral only
            active[idx] = 1
        basis_params.append(
            {
                "mult": list(V1_MULTIPLICITIES),
                "pshift": [1] * len(V1_MULTIPLICITIES),
                "phase_offset": list(V1_PHASE_OFFSETS),
                "is_active": active,
            }
        )
    w = [1.0] * len(phis) if weights is None else list(weights)
    curve, structured, coeff_map = module.fit_dihedrals(
        d, basis_params, phis, ref, mm, w
    )
    flat = np.array([structured[i][j] for i, j in coeff_map])
    return curve, flat


@pytest.mark.parametrize("sequence", [(0, 3), (0, 1, 2, 3, 5, 6)])
def test_matches_rotprof_gauss_jordan_on_well_conditioned_data(
    rotprof_legacy, surface_2d, sequence, capsys
):
    """New numerics == old numerics where the old ones were safe.

    ``rotprof.py`` builds the normal equations ``A^T W A`` and inverts them
    with a hand-written Gauss-Jordan routine.  On the well-conditioned 2-D
    reference surface the replacement (column-scaled ``lstsq``) agrees to
    ~1e-10, so the change of numerics is not a change of answer.
    """
    phis, ref, mm = surface_2d
    ref = ref - ref.min()
    mm = mm - mm.min() if abs(mm.min()) > 1e-8 else mm
    curve_old, coeffs_old = _rotprof_coeffs(
        rotprof_legacy, phis, ref, mm, sequence, 2
    )
    sol, A, labels = legacy_rotprof_fit(phis, ref, mm, sequence, mult0_rule="first")
    diff = np.max(np.abs(coeffs_old - sol.coeffs))
    curve_new = mm + A @ sol.coeffs
    print(f"\n  sequence {sequence}: max|coeff_old - coeff_new| = {diff:.3e}, "
          f"max|curve diff| = {np.max(np.abs(curve_old - curve_new)):.3e}, "
          f"cond = {sol.condition_number:.4f}, rank = {sol.rank}/{sol.n_columns}")
    assert diff < 1e-8
    assert np.allclose(curve_old, curve_new, atol=1e-9)


def test_matches_rotprof_with_nonuniform_weights(rotprof_legacy, surface_2d):
    """rotprof.py weights correctly (``sum w r^2``); we reproduce it."""
    phis, ref, mm = surface_2d
    rng = np.random.default_rng(3)
    w = rng.uniform(0.2, 3.0, size=ref.size)
    _curve, coeffs_old = _rotprof_coeffs(
        rotprof_legacy, phis, ref, mm, (0, 3, 5), 2, weights=w
    )
    sol, _A, _labels = legacy_rotprof_fit(
        phis, ref, mm, (0, 3, 5), weights=w, mult0_rule="first"
    )
    assert np.max(np.abs(coeffs_old - sol.coeffs)) < 1e-8


def test_rotprof_singular_configuration_splits_the_constant_arbitrarily(
    rotprof_legacy, surface_2d, capsys
):
    """What really happens in the singular configuration.

    With a mult-0 term on both dihedrals the normal equations are singular.
    ``rotprof.py`` notices (``det == 0``), writes a line to its log file and
    falls back to ``np.linalg.pinv`` of the normal equations.  That fallback
    is *not* garbage -- it is the minimum-norm solution, the same one our
    ``lstsq`` returns, as this test shows to 1e-10.  The problem is what
    minimum-norm *means* here: it splits the energy offset **equally** between
    the two collinear mult-0 columns, a number chosen by the regulariser and
    not by the data.  Those are the coefficients that get exported.  Our
    engine returns the same numbers but refuses to do so quietly: it flags
    ``rank_deficient`` and names the dependent column.
    """
    phis, ref, mm = surface_2d
    sequence = (0, 3, 5)
    basis_params = []
    for _i in range(2):
        active = [0] * len(V1_MULTIPLICITIES)
        for idx in sequence:
            active[idx] = 1  # mult-0 on BOTH dihedrals
        basis_params.append(
            {
                "mult": list(V1_MULTIPLICITIES),
                "pshift": [1] * len(V1_MULTIPLICITIES),
                "phase_offset": list(V1_PHASE_OFFSETS),
                "is_active": active,
            }
        )
    curve_old, structured, coeff_map = rotprof_legacy.fit_dihedrals(
        2, basis_params, phis, ref, mm, [1.0] * ref.size
    )
    coeffs_old = np.array([structured[i][j] for i, j in coeff_map])
    sol, A, labels = legacy_rotprof_fit(phis, ref, mm, sequence, mult0_rule="all")
    curve_new = mm + A @ sol.coeffs
    print(f"\n  singular config: max|coeff diff| = "
          f"{np.max(np.abs(coeffs_old - sol.coeffs)):.3e}, "
          f"max|curve diff| = {np.max(np.abs(curve_old - curve_new)):.3e}")
    print(f"  old coeffs: {np.array2string(coeffs_old, precision=4)}")
    print(f"  new coeffs: {np.array2string(sol.coeffs, precision=4)}")
    assert np.allclose(curve_old, curve_new, atol=1e-6), "the curve is fine"
    assert np.max(np.abs(coeffs_old - sol.coeffs)) < 1e-10, "pinv == min-norm lstsq"
    # the two collinear mult-0 coefficients come out exactly equal: the split
    # is the regulariser's choice, not the data's
    assert coeffs_old[0] == pytest.approx(coeffs_old[3], abs=1e-10)
    assert sol.rank_deficient
    assert any("n=0" in lab for lab in sol.dependent_labels)


def test_gauss_jordan_singularity_test_is_scale_dependent(rotprof_legacy, surface_2d):
    """``m_gjpdiag``'s ``abs(pivot) < 1e-8`` test is an ABSOLUTE threshold.

    The same, perfectly invertible normal-equations matrix is declared
    singular as soon as the energies (or the columns) are rescaled -- a change
    of units is enough.  The replacement never compares an absolute pivot: it
    scales every column to unit norm and uses an explicit relative ``rcond``.
    """
    phis, ref, mm = surface_2d
    A, _labels = legacy_design_matrix(phis, (0, 3, 5), mult0_rule="first")
    M = A.T @ A
    assert np.linalg.cond(M) < 1e4, "this matrix is perfectly invertible"
    _inv, det = rotprof_legacy.m_gjpdiag(M.copy().ravel(), M.shape[0])
    assert det != 0.0
    # scale every design-matrix column by 1e-6 (the normal equations scale by
    # 1e-12): same fitting problem, same condition number, now "singular"
    _inv, det_scaled = rotprof_legacy.m_gjpdiag((M * 1e-12).ravel(), M.shape[0])
    assert det_scaled == 0.0, "declared singular purely because of a rescale"
    assert np.linalg.cond(M * 1e-12) == pytest.approx(np.linalg.cond(M), rel=1e-6)


def test_rcond_is_explicit_and_changes_rank_decisions():
    """rcond is a documented setting, not a NumPy shape-dependent default."""
    P = grid(1, 15.0)
    c = np.cos(np.radians(P[:, 0]))
    A = np.column_stack([c, c + 1e-9 * np.sin(np.radians(P[:, 0]))])
    y = c * 2.0
    strict = solve_lls(A, y, rcond=1e-12, quiet=True)
    loose = solve_lls(A, y, rcond=1e-6, quiet=True)
    assert strict.rank == 2
    assert loose.rank == 1
    assert loose.rank_deficient and not strict.rank_deficient


def test_column_scaling_makes_rcond_meaningful(capsys):
    """Why the design matrix is column-scaled before ``lstsq``.

    Columns of a torsion design matrix do not have comparable norms (a
    ``shared`` column sums several instances; a nearly-aliased column is
    tiny).  An ``rcond`` applied to the *unscaled* matrix then truncates
    columns that are merely small, not dependent, and the fit silently loses
    a term.  After scaling each column to unit norm the same ``rcond`` keeps
    all three columns and the coefficients come out exact.
    """
    rng = np.random.default_rng(11)
    phi = rng.uniform(-180, 180, size=120)
    A = np.column_stack(
        [
            np.ones_like(phi),
            1e-6 * np.cos(np.radians(phi)),
            np.sin(np.radians(3 * phi)),
        ]
    )
    truth = np.array([2.0, 5.0e6, 1.0])
    y = A @ truth
    rcond = 1e-6
    sol = solve_lls(A, y, rcond=rcond, quiet=True)
    unscaled, _res, rank_unscaled, _sv = np.linalg.lstsq(A, y, rcond=rcond)
    err_scaled = float(np.max(np.abs((sol.coeffs - truth) / truth)))
    err_unscaled = float(np.max(np.abs((unscaled - truth) / truth)))
    print(f"\n  cond(A) = {np.linalg.cond(A):.3e}, cond(A^T A) = "
          f"{np.linalg.cond(A.T @ A):.3e}\n"
          f"  rcond={rcond}: scaled rank {sol.rank}/3 err {err_scaled:.3e}; "
          f"unscaled rank {rank_unscaled}/3 err {err_unscaled:.3e}")
    assert sol.rank == 3 and err_scaled < 1e-9
    assert rank_unscaled < 3 and err_unscaled > 0.1


def test_normal_equations_square_the_condition_number(capsys):
    """The other reason the normal equations were dropped."""
    rng = np.random.default_rng(12)
    phi = rng.uniform(-180, 180, size=60)
    basis = TorsionBasis.fourier({"q": (1, 2, 3, 4, 6)})
    A = basis.design_matrix({"q": phi})
    print(f"\n  cond(A) = {np.linalg.cond(A):.4f}, "
          f"cond(A^T A) = {np.linalg.cond(A.T @ A):.4f} "
          f"(ratio {np.linalg.cond(A.T @ A) / np.linalg.cond(A):.4f})")
    assert np.linalg.cond(A.T @ A) == pytest.approx(np.linalg.cond(A) ** 2, rel=1e-6)


def test_rank_and_cond_are_reported_in_the_fit_result():
    P = grid(2, 15.0)
    e = np.cos(np.radians(3 * P[:, 0])) + np.sin(np.radians(P[:, 1]))
    res = fit_surface(P, e, settings=FitSettings(term_search="none"))
    assert res.rank == res.n_params
    assert np.isfinite(res.condition_number)
    assert not res.rank_deficient
    assert res.column_labels[0] == "const"
    assert res.settings is not None and res.settings.rcond == 1e-10


def test_fewer_points_than_parameters_warns():
    rng = np.random.default_rng(5)
    P = rng.uniform(-180, 180, size=(5, 1))
    e = np.cos(np.radians(3 * P[:, 0]))
    with pytest.warns(RuntimeWarning, match="fewer points"):
        res = fit_surface(P, e, settings=FitSettings(term_search="none"))
    assert res.n_points < res.n_params
    assert res.rank_deficient


def test_on_rank_deficient_raise():
    P = grid(2, 30.0)
    A, labels = legacy_design_matrix(P, (0, 3), mult0_rule="all")
    y = np.cos(np.radians(P[:, 0]))
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_lls(A, y, labels=labels, on_rank_deficient="raise", quiet=True)


def test_solve_lls_rejects_bad_input():
    A = np.ones((4, 2))
    y = np.zeros(4)
    with pytest.raises(ValueError, match="non-finite"):
        solve_lls(A, np.array([0.0, np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="non-finite"):
        solve_lls(np.array([[1.0, np.nan], [1, 1], [1, 2], [1, 3]]), y)
    with pytest.raises(ValueError, match="weights must be non-negative"):
        solve_lls(A, y, np.array([1.0, -1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="all weights are zero"):
        solve_lls(A, y, np.zeros(4))
    with pytest.raises(ValueError, match="entries"):
        solve_lls(A, np.zeros(3))


# ==========================================================================
# issue 4: periodic duplicates
# ==========================================================================


def test_minus180_and_plus180_are_collapsed():
    angles = np.array([-180.0, -90.0, 0.0, 90.0, 180.0])
    e = np.array([1.0, 2.0, 3.0, 2.0, 1.2])
    data = fit_data_from_arrays(angles, e)
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        prepared = preprocess(data, FitSettings())
    assert prepared.n_points == 4
    assert prepared.n_dropped["periodic_duplicate"] == 1
    assert prepared.e_ref[0] == 1.0  # dedup_mode="first" keeps the first


def test_dedup_mean_mode_averages_the_duplicates():
    angles = np.array([-180.0, 0.0, 180.0])
    e = np.array([1.0, 3.0, 1.2])
    data = fit_data_from_arrays(angles, e)
    with pytest.warns(RuntimeWarning):
        prepared = preprocess(data, FitSettings(dedup_mode="mean"))
    assert prepared.n_points == 2
    assert prepared.e_ref[0] == pytest.approx(1.1)


def test_dedup_can_be_switched_off():
    angles = np.array([-180.0, 0.0, 180.0])
    e = np.array([1.0, 3.0, 1.2])
    data = fit_data_from_arrays(angles, e)
    prepared = preprocess(data, FitSettings(dedup_mode="off"))
    assert prepared.n_points == 3


def test_dedup_is_multidimensional():
    """A duplicate is a duplicate of the whole d-vector, not of one angle."""
    P = np.array([[-180.0, 30.0], [180.0, 30.0], [-180.0, 60.0]])
    e = np.array([1.0, 1.0, 2.0])
    data = fit_data_from_arrays(P, e)
    with pytest.warns(RuntimeWarning):
        prepared = preprocess(data, FitSettings())
    assert prepared.n_points == 2


def test_reference_2d_grid_has_periodic_duplicates(surface_2d, capsys):
    """ref_2d.dat is a 13x13 grid spanning -180..180: 25 of 169 are duplicates."""
    phis, ref, mm = surface_2d
    data = fit_data_from_arrays(phis, ref, mm)
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        prepared = preprocess(data, FitSettings())
    print(f"\n  ref_2d.dat: {data.n_points} points -> {prepared.n_points} after "
          f"periodic de-duplication ({prepared.n_dropped['periodic_duplicate']} dropped)")
    assert data.n_points == 169
    assert prepared.n_points == 144


# ==========================================================================
# issue 10: weights
# ==========================================================================


def test_weighted_lls_uses_sqrt_w():
    rng = np.random.default_rng(1)
    phi = rng.uniform(-180, 180, size=40)
    A = np.column_stack(
        [np.ones_like(phi), np.cos(np.radians(phi)), np.sin(np.radians(3 * phi))]
    )
    y = rng.normal(size=40)
    w = rng.uniform(0.1, 5.0, size=40)
    sol = solve_lls(A, y, w, quiet=True)
    sw = np.sqrt(w)
    direct = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    assert np.allclose(sol.coeffs, direct, atol=1e-10)
    # and it really is the minimiser of sum w r^2
    def obj(c):
        r = y - A @ c
        return float(np.sum(w * r * r))
    base = obj(sol.coeffs)
    for _ in range(20):
        pert = sol.coeffs + rng.normal(scale=1e-4, size=3)
        assert obj(pert) >= base - 1e-14


def test_v1_weighting_minimises_sum_w2_r2(v1_examples):
    """CONFIRMS the reading of v1's code: it multiplies rows by w, not sqrt(w).

    v1's ``_fit_dihedral`` sets ``A[i, col] *= weights[i]`` and
    ``b[i] *= weights[i]``, so it minimises ``sum w^2 r^2``.  Fitting the same
    basis with our ``sqrt(w)`` convention and weights ``w**2`` reproduces v1's
    coefficients exactly, which pins the claim down.
    """
    phi = v1_examples["qm_angles"]
    ref = v1_examples["qm_energies"]
    mm = v1_examples["mm_energies"]
    rng = np.random.default_rng(2)
    w = rng.uniform(0.3, 2.5, size=phi.size)

    v1 = fit_v1_profile(phi, ref, mm, weights=w, max_terms=6)
    sequence = V1_RUN_SEQUENCES[5]
    y = v1.ref_norm - v1.mm_norm
    sol_w2 = legacy_rotprof_fit(
        phi, v1.ref_norm, v1.mm_norm, sequence, weights=w ** 2,
        convention="amber", mult0_rule="first", rcond=1e-14,
    )[0]
    sol_w = legacy_rotprof_fit(
        phi, v1.ref_norm, v1.mm_norm, sequence, weights=w,
        convention="amber", mult0_rule="first", rcond=1e-14,
    )[0]
    assert np.allclose(v1.best_coeffs, sol_w2.coeffs, atol=1e-8)
    assert not np.allclose(v1.best_coeffs, sol_w.coeffs, atol=1e-3)
    assert y.size == phi.size


def test_boltzmann_weights_and_energy_cap():
    angles = np.linspace(-180, 175, 24)
    e = 5.0 * (1 + np.cos(np.radians(3 * angles))) + 100.0
    data = fit_data_from_arrays(angles, e)

    boltz = preprocess(data, FitSettings(weight_mode="boltzmann"))
    rel = e - e.min()
    assert np.allclose(boltz.weights, np.exp(-rel / 0.593))
    assert boltz.weights.max() == pytest.approx(1.0)

    capped = preprocess(data, FitSettings(energy_cap=5.0))
    assert capped.n_points < data.n_points
    assert np.all(capped.e_ref - e.min() <= 5.0 + 1e-12)
    assert capped.n_dropped["energy_cap"] == data.n_points - capped.n_points


def test_energy_cap_that_drops_everything_raises():
    angles = np.linspace(-180, 175, 12)
    e = np.arange(12.0)
    data = fit_data_from_arrays(angles, e)
    with pytest.raises(ValueError, match="dropped every point"):
        preprocess(data, FitSettings(energy_cap=-1.0))


def test_unknown_weight_mode_raises():
    data = fit_data_from_arrays(np.array([0.0, 90.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="weight_mode"):
        preprocess(data, FitSettings(weight_mode="gaussian"))


# ==========================================================================
# bonus finding: a coarse grid cannot identify the high periodicities
# ==========================================================================


def test_sixty_degree_grid_aliases_n6_onto_the_constant(capsys):
    """At a 60 deg step, ``cos(6 phi) == 1`` at every node.

    The n=6 cosine column becomes the constant column and the n=6 sine column
    becomes identically zero, so n=6 is *unidentifiable* -- not ill
    conditioned, unidentifiable.  This is a property of the sampling, not of
    the basis (Nyquist: a periodicity n needs more than 2n samples per turn),
    and it is why ``ref_3d.dat`` (60 deg grid) cannot support an n=6 term.
    """
    P = grid(1, 60.0)
    basis = TorsionBasis.fourier({"q": (1, 2, 3, 6)})
    A = basis.design_matrix({"q": P[:, 0]})
    labels = basis.labels
    j_cos6 = labels.index("q|cos n=6")
    j_sin6 = labels.index("q|sin n=6")
    print(f"\n  60 deg grid: cos(6 phi) column = {A[:, j_cos6]}, "
          f"sin(6 phi) column = {A[:, j_sin6]}")
    assert np.allclose(A[:, j_cos6], 1.0)
    assert np.allclose(A[:, j_sin6], 0.0)
    assert np.linalg.matrix_rank(A) < A.shape[1]
