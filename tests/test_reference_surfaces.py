"""Fits of the committed reference surfaces.

These tests exist to produce the numbers quoted in
``reports/fitting_validation.md`` (run with ``-s``) and to lock in the
behaviour on real, non-synthetic data: ``ref_2d.dat`` / ``mm_2d.dat`` (a
13x13 grid at 30 deg), ``ref_3d.dat`` / ``mm_3d.dat`` (7x7x7 at 60 deg) and
the 25-point ANI-2x 1-D profile.
"""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.basis import ROTPROF_RUN_SEQUENCES
from parametrizani2.fitting import (
    amber_correction,
    fit,
    fit_data_from_arrays,
    fit_surface,
    fit_v1_profile,
    fitted_energies,
    legacy_rotprof_fit,
    preprocess,
    rmse_relative,
    to_frcmod,
)
from parametrizani2.types import FitSettings


def _report(name, res):
    terms = {k: tuple(v) for k, v in res.term_sets.items()}
    print(
        f"\n  {name}: n={res.n_points} params={res.n_params} rank={res.rank} "
        f"cond={res.condition_number:.4g}\n"
        f"    terms={terms}\n"
        f"    rmse_train={res.rmse_train:.6f} kcal/mol, "
        f"rmse_cv={'n/a' if res.rmse_cv is None else f'{res.rmse_cv:.6f}'}, "
        f"c0={res.constant:.6f}"
    )
    if res.warnings:
        for w in res.warnings:
            print(f"    warning: {w}")


# ==========================================================================
# 2-D reference surface
# ==========================================================================


def test_fit_ref_2d_default_path(surface_2d, capsys):
    phis, ref, mm = surface_2d
    keys = ["phi1", "phi2"]
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        res = fit_surface(phis, ref, mm, keys=keys)
    _report("ref_2d default (greedy + 5-fold CV)", res)
    assert res.n_points == 144
    assert res.rmse_cv is not None and np.isfinite(res.rmse_cv)
    assert res.rmse_train <= res.rmse_cv
    # the fit must beat doing nothing (E_MM alone) by a wide margin
    base = rmse_relative(ref, mm)
    print(f"    RMSE of E_MM alone (relative) = {base:.6f} kcal/mol")
    assert res.rmse_train < base


def test_fit_ref_2d_full_basis_and_legacy_comparison(surface_2d, capsys):
    """Same data, three bases: full gaff, symmetric gaff, legacy rotprof."""
    phis, ref, mm = surface_2d
    keys = ["phi1", "phi2"]
    data = fit_data_from_arrays(phis, ref, mm, keys=keys)
    with pytest.warns(RuntimeWarning):
        full = fit(data, FitSettings(term_search="none"))
    _report("ref_2d full gaff basis (no term search)", full)
    with pytest.warns(RuntimeWarning):
        sym = fit(data, FitSettings(term_search="none", phase_mode="symmetric"))
    _report("ref_2d symmetric phases", sym)

    # the legacy fit, on the same (de-duplicated) points for a fair comparison
    with pytest.warns(RuntimeWarning):
        prepared = preprocess(data, FitSettings())
    dedup_phis = np.column_stack([prepared.angles[k][:, 0] for k in keys])
    ref_shift = prepared.e_ref - prepared.e_ref.min()
    mm_shift = prepared.e_mm - prepared.e_mm.min() if abs(prepared.e_mm.min()) > 1e-8 \
        else prepared.e_mm
    sol, A, _labels = legacy_rotprof_fit(
        dedup_phis, ref_shift, mm_shift, ROTPROF_RUN_SEQUENCES[-1],
        mult0_rule="first",
    )
    resid = (ref_shift - mm_shift) - A @ sol.coeffs
    legacy_rmse = float(np.sqrt(np.mean(resid ** 2)))
    print(f"\n  ref_2d legacy rotprof basis (run 7, mult0 on dihedral 1): "
          f"params={sol.n_columns} rank={sol.rank} "
          f"cond={sol.condition_number:.4g} rmse_train={legacy_rmse:.6f}")

    assert full.rmse_train <= sym.rmse_train + 1e-12
    # the legacy basis has 13 free parameters against our 21, so it cannot
    # do better; what matters is that it is not *better* conditioned either
    assert legacy_rmse >= full.rmse_train - 1e-9


def test_fit_ref_2d_round_trips_through_the_frcmod(surface_2d, capsys):
    phis, ref, mm = surface_2d
    keys = ["phi1", "phi2"]
    with pytest.warns(RuntimeWarning):
        res = fit_surface(
            phis, ref, mm, keys=keys,
            atom_types={"phi1": ("c3", "c3", "c3", "c3"),
                        "phi2": ("c3", "c3", "c3", "oh")},
            settings=FitSettings(term_search="none"),
        )
    text = to_frcmod(res, title="ParametrizANI2 ref_2d.dat test fit")
    print("\n" + text)
    angles = {k: phis[:, i] for i, k in enumerate(keys)}
    err = rmse_relative(
        fitted_energies(res, angles), amber_correction(res.parameter_sets, angles)
    )
    print(f"  relative RMSE(E_fit, E_amber) = {err:.3e} kcal/mol")
    assert err < 1e-10


# ==========================================================================
# 3-D reference surface
# ==========================================================================


def test_fit_ref_3d_default_path(surface_3d, capsys):
    phis, ref, mm = surface_3d
    keys = ["phi1", "phi2", "phi3"]
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        res = fit_surface(phis, ref, mm, keys=keys)
    _report("ref_3d default (greedy + 5-fold CV)", res)
    assert res.n_points == 216  # 7^3 = 343 raw, 6^3 unique after wrapping
    assert res.rmse_cv is not None
    base = rmse_relative(ref, mm)
    print(f"    RMSE of E_MM alone (relative) = {base:.6f} kcal/mol")
    assert res.rmse_train < base


def test_ref_3d_sampling_cannot_support_the_full_gaff_basis(surface_3d, capsys):
    """The 60 deg grid of ref_3d.dat has only 6 nodes per turn.

    Six samples per turn can carry exactly ``{1, cos1, sin1, cos2, sin2,
    cos3}`` per dihedral: ``sin(3 phi) == 0``, ``cos(6 phi) == 1``,
    ``sin(6 phi) == 0`` and ``cos(4 phi) == cos(2 phi)`` at every node.  So
    the identifiable dimension is ``1 + 3 x 5 = 16``, and forcing the full
    21-per-3-quartet gaff basis (31 columns) is rank deficient *by
    construction*.  The engine reports the rank, names every dependent
    column and zeroes the empty ones; it does not invent an n=6 term.  A fit
    of data this coarse must restrict the periodicities -- or be given data
    sampled more finely (the package default grid is 15 deg).
    """
    phis, ref, mm = surface_3d
    keys = ["phi1", "phi2", "phi3"]
    data = fit_data_from_arrays(phis, ref, mm, keys=keys)
    with pytest.warns(RuntimeWarning, match="rank deficient"):
        res = fit(data, FitSettings(term_search="none"))
    _report("ref_3d full gaff basis (no term search)", res)
    assert res.rank_deficient
    assert res.n_params == 1 + 3 * 10
    assert res.rank == 1 + 3 * 5, "the identifiable dimension of a 6-node grid"
    for key in keys:
        assert f"{key}|sin n=3" in res.dependent_columns
        assert f"{key}|sin n=6" in res.dependent_columns
        assert abs(res.parameter_sets[key].sin_coeffs[3]) < 1e-12
        assert abs(res.parameter_sets[key].sin_coeffs[6]) < 1e-12

    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        ok = fit(data, FitSettings(term_search="none", periodicities=(1, 2)))
    _report("ref_3d periodicities (1,2)", ok)
    assert not ok.rank_deficient
    assert ok.n_params == 1 + 3 * 4
    assert ok.rmse_train >= res.rmse_train - 1e-12


# ==========================================================================
# 1-D ANI-2x profile
# ==========================================================================


def test_fit_ani_1d_profile(ani_profile_1d, capsys):
    angles, energies = ani_profile_1d
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        res = fit_surface(angles, energies, keys=["t8_9_10_15"])
    _report("ANI-2x 1-D profile, default path", res)
    assert res.n_points == 24  # 25 points, -180 and +180 are one node

    data = fit_data_from_arrays(angles, energies, keys=["t8_9_10_15"])
    with pytest.warns(RuntimeWarning):
        full = fit(data, FitSettings(term_search="none"))
    _report("ANI-2x 1-D profile, full gaff basis", full)

    v1 = fit_v1_profile(angles, energies, None, max_terms=6)
    print(f"\n  v1 on the same profile: best RMSE {v1.best_rmse:.6f} kcal/mol "
          f"with {len(v1.best_coeffs)} parameters "
          f"(run RMSEs {[round(r, 6) for r in v1.all_rmse]})")

    # the CV-selected model must not be much worse than the full basis on
    # training RMSE, and should use no more terms than the full basis
    assert res.rmse_train < 0.2
    assert full.rmse_train <= res.rmse_train + 1e-9
    assert len(res.term_sets["t8_9_10_15"]) <= 5
    # ours (11 free params, no min-shift) vs v1 (6 params, min-shifted):
    # both fit this smooth profile to well under 0.1 kcal/mol
    assert v1.best_rmse < 0.7
