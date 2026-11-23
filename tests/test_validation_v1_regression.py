"""Phase 3 task 1: the ``d = 1`` v1 regression, re-asserted independently.

These tests do **not** reuse ``parametrizani2.fitting``'s v1 code to decide
what the right answer is.  They use the independent re-implementation in
``benchmarks/validation/v1_regression.py``, written from v1's documented
model, and require all four implementations (independent, frozen baseline,
live installed v1, ParametrizANI2) to agree to 1e-6 -- DESIGN section 7.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.validation.v1_regression import (
    V1_MULT,
    V1_OFFSET,
    V1_SEQUENCES,
    _independent_v1_fit,
    load_cases,
    phase_convention_report,
)

TOL = 1e-6


@pytest.fixture(scope="module")
def cases():
    found = load_cases()
    if not found:
        pytest.skip("no d=1 reference data available (need reference/)")
    return found


def _require(cases, name):
    if name not in cases:
        pytest.skip(f"data set {name!r} not available in this checkout")
    return cases[name]


# --------------------------------------------------------------------------
# the hard contractual requirement
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,max_terms",
    [("qm+mm", 6), ("ani", 6), ("ani2x_rotprof_1d", 6),
     ("vinyl_acetate_workflow", 4)],
)
def test_pani2_reproduces_the_independent_v1_fit(cases, name, max_terms):
    """ParametrizANI2's ``basis='v1'`` path == an independent re-derivation."""
    from parametrizani2.fitting import fit_v1_profile

    case = _require(cases, name)
    mine = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=max_terms
    )
    ours = fit_v1_profile(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=max_terms
    )
    assert np.allclose(mine["all_rmse"], ours.all_rmse, atol=TOL, rtol=0)
    for a, b in zip(mine["coefficients"], ours.coefficients):
        assert np.allclose(a, b, atol=TOL, rtol=0)
    assert np.allclose(mine["best_fit"], ours.best_fit, atol=TOL, rtol=0)


@pytest.mark.parametrize(
    "name,max_terms",
    [("qm+mm", 6), ("ani", 6), ("ani2x_rotprof_1d", 6),
     ("vinyl_acetate_workflow", 4)],
)
def test_live_installed_v1_matches_the_independent_fit(cases, name, max_terms):
    """The installed v1 package itself == the independent re-derivation.

    This is what makes the agreement in the test above *evidence*: both
    independent implementations land on the same numbers as v1 itself.
    """
    pytest.importorskip("parametrizani.dihedral_optimizer")
    import tempfile

    from parametrizani.dihedral_optimizer import DihedralOptimizer

    case = _require(cases, name)
    mine = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=max_terms
    )
    with tempfile.TemporaryDirectory() as tmp:
        opt = DihedralOptimizer(max_terms=max_terms, work_dir=tmp)
        mm = None if case["e_mm"] is None else list(map(float, case["e_mm"]))
        live = opt.run_optimization(
            list(map(float, case["angles"])),
            list(map(float, case["e_ref"])),
            mm_energies=mm,
        )
    assert np.allclose(mine["all_rmse"], live["all_rmse"], atol=TOL, rtol=0)
    for a, b in zip(mine["coefficients"], live["coefficients"]):
        assert np.allclose(a, b, atol=TOL, rtol=0)


def test_frozen_baseline_matches_the_independent_fit(cases):
    """The committed JSON baseline is reproduced exactly, not just closely."""
    import json
    import os

    from benchmarks.validation.v1_regression import REPO

    path = os.path.join(REPO, "benchmarks", "v1_baseline", "qm_mm_baseline.json")
    if not os.path.isfile(path):
        pytest.skip("frozen baseline not present")
    with open(path) as fh:
        base = json.load(fh)
    case = _require(cases, "qm+mm")
    mine = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=6
    )
    # the JSON carries full double precision, so this is exact, not 1e-6
    assert np.allclose(mine["all_rmse"], base["all_rmse"], atol=1e-12, rtol=0)
    for a, b in zip(mine["coefficients"], base["coefficients"]):
        assert np.allclose(a, b, atol=1e-12, rtol=0)
    assert abs(mine["best_rmse"] - base["rmse"]) < 1e-12


# --------------------------------------------------------------------------
# the DESIGN section 3.1 phase-convention claim
# --------------------------------------------------------------------------


def test_the_two_phase_conventions_give_identical_columns(cases):
    """v1's ``cos(n phi - off)`` == rotprof's ``cos(n (phi - off))`` here.

    Not approximately: *identically*, on every one of v1's six run
    sequences, because the single term where the two differ is never
    activated.  DESIGN section 3.1.
    """
    case = cases[sorted(cases)[0]]
    rep = phase_convention_report(case["angles"])
    assert rep["max_abs_column_difference_over_all_sequences"] == 0.0


def test_the_term_that_would_break_the_conventions_is_never_activated(cases):
    """Pin *why* the conventions agree, so a term-list change is caught.

    Exactly one entry of v1's term list -- ``mult=2, offset=120`` at index 4
    -- has different columns under the two conventions, and no run sequence
    contains it.  If anyone adds it, this test fails and the equivalence
    claim in DESIGN section 3.1 stops holding.
    """
    case = cases[sorted(cases)[0]]
    rep = phase_convention_report(case["angles"])
    differing = rep["terms_that_would_differ"]
    assert len(differing) == 1
    only = differing[0]
    assert (only["mult"], only["offset"]) == (2, 120.0)
    assert only["activated"] is False
    assert only["index"] in rep["terms_never_activated"]
    # and it is the *only* unactivated term, i.e. the coincidence is exact
    assert rep["terms_never_activated"] == [4]
    assert all(4 not in seq for seq in V1_SEQUENCES)
    assert (V1_MULT[4], V1_OFFSET[4]) == (2, 120.0)


def test_v1_weights_rows_not_sqrt_rows(cases):
    """DESIGN section 3.7: v1 minimises ``sum w^2 r^2``, not ``sum w r^2``.

    Reproduced by the independent implementation, so the claim is checked
    against v1 rather than asserted about it.
    """
    pytest.importorskip("parametrizani.dihedral_optimizer")
    import tempfile

    from parametrizani.dihedral_optimizer import DihedralOptimizer

    case = _require(cases, "qm+mm")
    n = int(np.size(case["angles"]))
    rng = np.random.default_rng(7)
    w = 0.5 + rng.random(n)
    mine = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=6, weights=w
    )
    with tempfile.TemporaryDirectory() as tmp:
        opt = DihedralOptimizer(max_terms=6, work_dir=tmp)
        live = opt.run_optimization(
            list(map(float, case["angles"])),
            list(map(float, case["e_ref"])),
            mm_energies=list(map(float, case["e_mm"])),
            weights=list(map(float, w)),
        )
    for a, b in zip(mine["coefficients"], live["coefficients"]):
        assert np.allclose(a, b, atol=TOL, rtol=0)
    # and a sqrt-weighted solve is genuinely different, so the test has teeth
    sqrt_w = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=6,
        weights=np.sqrt(w),
    )
    assert not np.allclose(
        sqrt_w["coefficients"][-1], mine["coefficients"][-1], atol=1e-6
    )
