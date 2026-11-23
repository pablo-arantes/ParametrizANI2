"""The hard requirement: ``d = 1`` reproduces ParametrizANI v1 to 1e-6.

``basis="v1"`` reproduces v1's term list, its six run sequences, its
``cos(n*phi - offset)`` convention, its min-shifting, its ``rcond=None``
unscaled ``lstsq`` and its "largest term set wins" selection.  Two v1
behaviours are reproduced *only* in this mode and are asserted here so that
they stay documented: the ``mult=0`` coefficient never reaches the frcmod,
and v1 writes negative ``PK``.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.basis import V1_RUN_SEQUENCES, TorsionBasis
from parametrizani2.fitting import (
    amber_correction,
    fit,
    fit_data_from_arrays,
    fit_v1_profile,
    fitted_energies,
    rmse_relative,
    solve_lls,
    to_frcmod,
)
from parametrizani2.types import FitSettings

# captured from v1 on examples/qm.dat + mm.dat with max_terms=6
V1_RUN_RMSE = [
    15.1485146183,
    0.9832011437,
    0.9503921376,
    0.9436546957,
    0.9410542761,
    0.9410509143,
]
V1_RUN6_COEFFS = [
    13.3994021651,
    -0.0998976926,
    -0.0042753956,
    -13.9554717043,
    0.3725592957,
    -0.1088336021,
]
V1_BEST_RMSE = 0.941050914286
TOL = 1e-6


def test_v1_regression_against_the_captured_baseline(v1_examples, capsys):
    """THE regression: every run RMSE and every run-6 coefficient to 1e-6."""
    v1 = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    print("\n  run   RMSE (ours)      RMSE (v1)        |diff|")
    for i, (got, want) in enumerate(zip(v1.all_rmse, V1_RUN_RMSE), start=1):
        print(f"  {i}   {got:14.10f}  {want:14.10f}  {abs(got - want):.3e}")
    print("  run-6 coefficients:")
    for got, want in zip(v1.coefficients[5], V1_RUN6_COEFFS):
        print(f"      {got:16.10f}  {want:16.10f}  {abs(got - want):.3e}")

    assert len(v1.all_rmse) == 6
    for got, want in zip(v1.all_rmse, V1_RUN_RMSE):
        assert got == pytest.approx(want, abs=TOL)
    for got, want in zip(v1.coefficients[5], V1_RUN6_COEFFS):
        assert got == pytest.approx(want, abs=TOL)
    assert v1.best_rmse == pytest.approx(V1_BEST_RMSE, abs=TOL)
    assert v1.best_index == 5
    assert v1.best_sequence == V1_RUN_SEQUENCES[5]


def test_matches_the_installed_v1_on_qm_mm(v1_examples, v1_optimizer_cls, tmp_path):
    """Not just the captured numbers: the installed v1 itself, run live."""
    opt = v1_optimizer_cls(max_terms=6, work_dir=str(tmp_path))
    ref = opt.run_optimization(
        list(v1_examples["qm_angles"]),
        list(v1_examples["qm_energies"]),
        list(v1_examples["mm_energies"]),
        atom_types=["c3", "c3", "c3", "c3"],
    )
    ours = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    assert np.allclose(ref["all_rmse"], ours.all_rmse, atol=TOL)
    for i in range(6):
        assert np.allclose(ref["coefficients"][i], ours.coefficients[i], atol=TOL)
    assert np.allclose(ref["best_fit"], ours.best_fit, atol=TOL)
    assert np.allclose(ref["energies_reference"], ours.ref_norm, atol=1e-12)
    assert np.allclose(ref["energies_mm"], ours.mm_norm, atol=1e-12)


def test_ani_dat_is_the_ani2x_profile(v1_examples, ani_profile_1d, capsys):
    """v1's examples/ani.dat is the ANI-2x_rotprof_8_9_10_15 profile.

    Same 25-point scan (-180 to 180 in 15 degree steps), but the two files
    use **different zeros** (each is shifted so that a different point is
    exactly 0) and the ``.dat`` is rounded to 3 decimals, so they agree only
    on *relative* energies and only to ~0.01 kcal/mol -- which is exactly why
    issue 5 insists on relative comparisons.
    """
    _angles, energies = ani_profile_1d
    ani = v1_examples["ani_energies"]
    offset = float(np.mean(ani - energies))
    worst = float(np.max(np.abs((ani - ani.mean()) - (energies - energies.mean()))))
    print(f"\n  ani.dat vs ANI-2x_rotprof file: constant offset {offset:.6f}, "
          f"relative RMSE {rmse_relative(ani, energies):.3e}, "
          f"worst point {worst:.4f} kcal/mol")
    assert ani.size == energies.size == 25
    assert not np.allclose(ani, energies, atol=1e-3)
    assert rmse_relative(ani, energies) < 5e-3
    assert worst < 0.012


def test_matches_the_installed_v1_on_the_ani_profile(
    v1_examples, ani_profile_1d, v1_optimizer_cls, tmp_path, capsys
):
    """Second data set, no MM side (E_MM = 0), same 1e-6 agreement."""
    angles, _e = ani_profile_1d
    energies = v1_examples["ani_energies"]
    opt = v1_optimizer_cls(max_terms=6, work_dir=str(tmp_path))
    ref = opt.run_optimization(list(angles), list(energies), None,
                               atom_types=["c3", "c3", "c3", "c3"])
    ours = fit_v1_profile(angles, energies, None, max_terms=6)
    print("\n  ani.dat run RMSE (ours vs v1):")
    for a, b in zip(ours.all_rmse, ref["all_rmse"]):
        print(f"    {a:14.10f}  {b:14.10f}  {abs(a - b):.3e}")
    assert np.allclose(ref["all_rmse"], ours.all_rmse, atol=TOL)
    for i in range(6):
        assert np.allclose(ref["coefficients"][i], ours.coefficients[i], atol=TOL)


def test_matches_the_installed_v1_on_the_raw_ani2x_file(
    ani_profile_1d, v1_optimizer_cls, tmp_path
):
    angles, energies = ani_profile_1d
    opt = v1_optimizer_cls(max_terms=6, work_dir=str(tmp_path))
    ref = opt.run_optimization(list(angles), list(energies), None)
    ours = fit_v1_profile(angles, energies, None, max_terms=6)
    assert np.allclose(ref["all_rmse"], ours.all_rmse, atol=TOL)
    assert np.allclose(ref["best_fit"], ours.best_fit, atol=TOL)


def test_max_terms_selects_the_largest_run_not_the_best(v1_examples):
    """v1's selection rule, reproduced only in this mode."""
    for max_terms in (1, 3, 6):
        v1 = fit_v1_profile(
            v1_examples["qm_angles"],
            v1_examples["qm_energies"],
            v1_examples["mm_energies"],
            max_terms=max_terms,
        )
        assert v1.best_index == max_terms - 1
        assert v1.best_rmse == v1.all_rmse[-1]


def test_fit_dispatches_to_the_v1_path(v1_examples):
    data = fit_data_from_arrays(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        keys=["c3-c3-c3-c3"],
    )
    res = fit(data, FitSettings(basis="v1"))
    assert res.rmse_train == pytest.approx(V1_BEST_RMSE, abs=TOL)
    assert res.n_params == 6
    assert any("compatibility mode" in w for w in res.warnings)


def test_basis_v1_refuses_more_than_one_dihedral():
    rng = np.random.default_rng(0)
    phis = rng.uniform(-180, 180, size=(30, 2))
    data = fit_data_from_arrays(phis, np.zeros(30), keys=["a", "b"])
    with pytest.raises(ValueError, match="d=1 compatibility mode"):
        fit(data, FitSettings(basis="v1"))


def test_basis_v1_refuses_shared_instances():
    rng = np.random.default_rng(0)
    phis = rng.uniform(-180, 180, size=(30, 2))
    data = fit_data_from_arrays(phis, np.zeros(30), keys=["a", "a"])
    with pytest.raises(ValueError, match="shared torsion instances"):
        fit(data, FitSettings(basis="v1"))


def test_the_two_phase_conventions_span_the_same_space(capsys):
    """CONFIRMS the conventions claim.

    v1 uses ``cos(n*phi - offset)``, ``rotprof.py`` uses
    ``cos(n*(phi - offset))``.  They differ at ``n=2, offset=120``
    (``-120`` vs ``-240`` degrees), but with *both* members of a 0/120 pair
    active each pair spans ``{cos(n phi), sin(n phi)}``, so the fitted curve
    and the RMSE are identical and only the coefficient split differs.  v1
    never activates its ``mult=2, offset=120`` term, so on v1's run sequences
    the two conventions agree term for term as well.
    """
    phi = np.linspace(-180.0, 170.0, 36)
    y = 1.3 * np.cos(np.radians(2 * phi)) + 0.7 * np.sin(np.radians(2 * phi)) + 4.0

    fits = {}
    for conv in ("amber", "rotprof"):
        basis = TorsionBasis.legacy(
            ["q"], (0, 1, 2, 3, 4),  # includes BOTH n=2 columns
            convention=conv,
        )
        A = basis.design_matrix({"q": phi})
        sol = solve_lls(A, y, quiet=True)
        fits[conv] = (A @ sol.coeffs, sol.coeffs)

    curve_a, coeff_a = fits["amber"]
    curve_r, coeff_r = fits["rotprof"]
    print(f"\n  max|curve_amber - curve_rotprof| = "
          f"{np.max(np.abs(curve_a - curve_r)):.3e}")
    print(f"  max|coeff_amber - coeff_rotprof| = "
          f"{np.max(np.abs(coeff_a - coeff_r)):.3e}")
    assert np.allclose(curve_a, curve_r, atol=1e-9), "same span, same fit"
    assert np.max(np.abs(coeff_a - coeff_r)) > 1e-3, "different split"

    # on v1's run sequences the n=2/offset=120 column is never active, so the
    # two conventions produce literally the same columns
    for sequence in V1_RUN_SEQUENCES:
        a = TorsionBasis.legacy(["q"], sequence, convention="amber")
        r = TorsionBasis.legacy(["q"], sequence, convention="rotprof")
        Aa = a.design_matrix({"q": phi})
        Ar = r.design_matrix({"q": phi})
        assert np.allclose(Aa, Ar, atol=1e-12), sequence


def test_v1_drops_the_mult0_coefficient_from_the_frcmod(v1_examples, capsys):
    """v1 quirk 1: a ~26.8 kcal/mol constant never reaches the force field."""
    v1 = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    block = v1.frcmod_block_v1(["c3", "c3", "c3", "c3"])
    print("\n  v1's own frcmod block:\n" + block)
    terms = v1.terms()
    assert terms[0][0] == 0, "the first term is the mult-0 constant"
    mult0_coeff = terms[0][2]
    dropped_constant = mult0_coeff * 2.0  # (1 + cos(0)) = 2
    print(f"  dropped constant = 2 * {mult0_coeff:.6f} = "
          f"{dropped_constant:.4f} kcal/mol")
    assert dropped_constant == pytest.approx(26.7988, abs=1e-3)
    assert len(block.splitlines()) == 1 + 5, "6 fitted terms, 5 written"
    written_pn = [abs(float(line.split()[-1])) for line in block.splitlines()[1:]]
    assert 0.0 not in written_pn, "no periodicity-0 line is written"
    assert sorted(written_pn) == [1.0, 1.0, 2.0, 3.0, 6.0]


def test_v1_writes_negative_pk_and_we_do_not(v1_examples):
    """v1 quirk 2: negative ``PK``.  Ours folds the sign into the phase."""
    v1 = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    block = v1.frcmod_block_v1(["c3", "c3", "c3", "c3"])
    pks = [float(line.split()[2]) for line in block.splitlines()[1:]]
    assert min(pks) < 0.0, "v1 emits negative PK"

    res = v1.as_fit_result(atom_types=("c3", "c3", "c3", "c3"))
    assert all(t.pk >= 0.0 for t in res.parameter_sets["v1"].terms)
    assert "NOT exportable" in to_frcmod(res)


def test_v1_frcmod_block_is_byte_identical_to_the_installed_v1(
    v1_examples, v1_optimizer_cls, tmp_path
):
    opt = v1_optimizer_cls(max_terms=6, work_dir=str(tmp_path))
    ref = opt.run_optimization(
        list(v1_examples["qm_angles"]),
        list(v1_examples["qm_energies"]),
        list(v1_examples["mm_energies"]),
        atom_types=["c3", "c3", "c3", "c3"],
    )
    ours = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    assert ours.frcmod_block_v1(["c3", "c3", "c3", "c3"]) == ref["frcmod_params"]


def test_as_fit_result_preserves_the_v1_energy_exactly(v1_examples):
    """The v1 coefficients re-expressed as constant + cos/sin pairs."""
    v1 = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    res = v1.as_fit_result(atom_types=("c3", "c3", "c3", "c3"))
    rebuilt = fitted_energies(res, {"v1": v1.angles}, v1.mm_norm)
    assert np.allclose(rebuilt, v1.best_fit, atol=1e-10)
    # and the exported AMBER terms reproduce it up to the unexportable constant
    e_amber = amber_correction(res.parameter_sets, {"v1": v1.angles}) + v1.mm_norm
    assert rmse_relative(rebuilt, e_amber) < 1e-10


def test_v1_mode_keeps_periodic_duplicates(v1_examples):
    """qm.dat has 13 points, 0 and 360 being the same node.

    v1 fits both, and the regression therefore must too: de-duplication is a
    default-path behaviour, switched off in the compatibility mode.
    """
    assert v1_examples["qm_angles"].size == 13
    v1 = fit_v1_profile(
        v1_examples["qm_angles"],
        v1_examples["qm_energies"],
        v1_examples["mm_energies"],
        max_terms=6,
    )
    assert v1.angles.size == 13
    assert v1.best_fit.size == 13
    # the duplicated node does not even carry the same energy in v1's input
    assert v1_examples["qm_energies"][0] != v1_examples["qm_energies"][-1]
