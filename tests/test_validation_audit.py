"""Phase 3 task 5: the remaining invariants, as tests.

Covers the silent-failure requirements (failed points logged and excluded,
never fitted as NaN or garbage), the export conventions, the relationship
between the ``shared`` instance list and the set of terms the frcmod
actually removes, and regression guards on the ``angle_source`` and
``cv_tol`` numbers this report quotes.

Everything here runs off the committed ground-truth grids.  Tests that need
AmberTools or OpenMM skip cleanly.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

GRIDS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks", "ground_truth",
)
MOLECULES = ["butane", "butanol", "ccssco"]


def _grid(name, geoms=False):
    if not os.path.isfile(os.path.join(GRIDS, f"{name}_grid.npz")):
        pytest.skip(f"ground-truth grid {name!r} not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth

    return load_ground_truth(name, with_geometries=geoms)


# --------------------------------------------------------------------------
# silent failures
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", MOLECULES)
def test_failed_points_are_excluded_and_counted(name):
    """DESIGN 5: failures are logged and excluded, never fitted."""
    from benchmarks.validation.audit import silent_failure_audit

    rec = silent_failure_audit(name)
    assert rec["dropped_equals_not_ok"], (
        f"{name}: {rec['n_not_ok']} point(s) are ok=False but "
        f"{rec['dropped_total']} were dropped"
    )
    assert rec["n_points_fitted"] == rec["n_points_in_grid"] - rec["n_not_ok"]
    if rec["n_not_ok"]:
        # and the reason is carried, not discarded
        assert rec["n_dropped_reported"]
        assert all("not ok" in k for k in rec["n_dropped_reported"])


@pytest.mark.parametrize("name", MOLECULES)
def test_nothing_non_finite_reaches_the_fit(name):
    from benchmarks.validation.audit import silent_failure_audit

    rec = silent_failure_audit(name)
    assert rec["design_matrix_all_finite"]
    assert rec["coefficients_all_finite"]
    assert rec["rmse_train_finite"]


@pytest.mark.parametrize("name", MOLECULES)
def test_exported_terms_obey_the_amber_conventions(name):
    """``PK >= 0`` by construction and ``PHASE`` in ``[0, 360)``."""
    from benchmarks.validation.audit import silent_failure_audit

    rec = silent_failure_audit(name)
    assert rec["exported_pk_all_nonnegative"]
    assert rec["exported_phase_in_range"]


def test_the_shipped_ccssco_grid_has_no_failed_nodes():
    """A guard on the benchmark itself, so a silent regeneration is noticed.

    **Re-measured (pre-audit item 5).** This test previously asserted that
    the ccssco grid carries **four** ``FixInternals`` non-convergences, and
    it did its job: the multi-start rebuild recovered all four, so the
    assertion failed and the change was noticed rather than absorbed.

    The old observation is not discarded - it moved to
    :func:`test_the_superseded_ccssco_grid_still_carries_its_four_failures`
    below, which keeps the coverage that a failed point is recorded with a
    reason and excluded from the mask.  Net coverage is higher than before:
    the rebuilt grid is pinned at zero failures *and* the failure-handling
    path is still exercised.
    """
    gt = _grid("ccssco")
    assert gt.n_points == 5832
    assert int(np.sum(~gt.mask())) == 0, (
        "the shipped ccssco grid should have no failed nodes after the "
        "multi-start rebuild; a non-zero count means it was regenerated "
        "single-template or the rebuild regressed"
    )
    geom = gt.meta.get("geometry", {})
    assert geom.get("strategy") == "multi-start/rdkit-sequential"
    assert int(geom.get("n_starts", 0)) >= 4


def test_the_superseded_ccssco_grid_still_carries_its_four_failures():
    """The failure-handling path, preserved on the single-start grid.

    Keeps exactly what the pre-rebuild version of the test above covered:
    a point that fails its constrained optimization is stored with
    ``ok=False`` and a reason naming the cause, and is excluded from the
    usable mask rather than fitted as NaN.
    """
    if not os.path.isfile(os.path.join(GRIDS, "singlestart", "ccssco_grid.npz")):
        pytest.skip("superseded single-start ccssco grid not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("ccssco", variant="singlestart")
    assert gt.n_points == 5832
    assert int(np.sum(~gt.mask())) == 4
    reasons = {str(r) for r, ok in zip(gt.arrays["reason"], gt.mask()) if not ok}
    assert all("FixInternals" in r for r in reasons)


# --------------------------------------------------------------------------
# the shared instance list vs what the frcmod removes
# --------------------------------------------------------------------------


@pytest.mark.needs_ambertools
@pytest.mark.parametrize("name", MOLECULES)
def test_the_shared_instance_list_is_the_set_whose_gaff_energy_is_removed(name):
    """Ties the fitting basis to the zeroing invariant.

    A ``shared`` column must sum over exactly the torsions whose GAFF
    energy ``E_MM`` removed and which the frcmod overwrites.  That is every
    torsion on a driven central **type** bond -- not the index-level set the
    grids store, which omits 9 torsions on butanol and 18 on butane.
    """
    pytest.importorskip("openmm")
    from benchmarks.validation.systems import cached_only
    from benchmarks.validation.zeroing import prmtop_proper_terms
    from benchmarks.validation.gtfit import instances_on_zeroed_type_bonds

    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached topology for {name!r}")
    gt = _grid(name)
    inst = instances_on_zeroed_type_bonds(gt, sysinfo)

    from parametrizani2.mm import MMSettings, RestrainedMinimizer

    minimizer = RestrainedMinimizer(
        sysinfo.prmtop, inventory=sysinfo.inventory,
        settings=MMSettings(check_structure=False),
    )
    # one instance per zeroed torsion TERM
    assert len(inst) == minimizer.zeroing.n_zeroed_terms
    # and the quartet keys agree
    assert set(i.quartet_key for i in inst) == set(
        minimizer.zeroing.zeroed_quartet_keys
    )


@pytest.mark.needs_ambertools
def test_the_grids_instance_list_is_smaller_than_the_correct_one(name="butanol"):
    """Pin the Phase 3 finding, with the exact counts."""
    from benchmarks.validation.gtfit import (
        instances_from_grid,
        instances_on_zeroed_type_bonds,
    )
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    gt = _grid(name)
    assert len(instances_from_grid(gt)) == 18
    assert len(instances_on_zeroed_type_bonds(gt, sysinfo)) == 27


# --------------------------------------------------------------------------
# angle_source (DESIGN 11.1)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,mean_max,abs_max", [("butanol", 0.6, 3.0), ("ccssco", 0.8, 10.0)]
)
def test_the_two_relaxed_geometries_agree_to_about_half_a_degree(
    name, mean_max, abs_max
):
    """DESIGN 11.1 asks for this inconsistency to be quantified, not hidden.

    The reference and MM sides relax independently, so their achieved angles
    differ.  This pins the size: a regression that let them drift further
    would change what ``angle_source`` means.
    """
    from parametrizani2.types import wrap_deg

    gt = _grid(name)
    m = gt.mask()
    delta = np.abs(wrap_deg(
        np.asarray(gt.arrays["angles_ref"])[m]
        - np.asarray(gt.arrays["angles_mm"])[m]
    ))
    assert float(np.mean(delta)) < mean_max
    assert float(np.max(delta)) < abs_max


@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_the_reference_side_hits_its_target_and_the_mm_side_does_not(name):
    """Why ``angle_source`` is a real choice: the two sides differ by design.

    ``FixInternals`` *constrains* the reference side, so it lands on the
    requested angle exactly.  The MM side is *restrained*, so it settles
    wherever the restraint balances the MM force.
    """
    from parametrizani2.types import wrap_deg

    gt = _grid(name)
    m = gt.mask()
    tgt = np.asarray(gt.target)[m]
    d_ref = np.abs(wrap_deg(np.asarray(gt.arrays["angles_ref"])[m] - tgt))
    d_mm = np.abs(wrap_deg(np.asarray(gt.arrays["angles_mm"])[m] - tgt))
    assert float(np.mean(d_ref)) < 1e-3
    assert float(np.mean(d_mm)) > 1e-2


# --------------------------------------------------------------------------
# cv_tol (DESIGN 5.1)
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_loosening_cv_tol_costs_more_in_shared_mode_than_in_nominal(name):
    """The correction to DESIGN 5.1's "~0.03 kcal/mol".

    That figure is a ``nominal``-mode, butanol-only number.  In the shipped
    ``shared`` mode the cost of ``cv_tol = 0.05`` is several times larger,
    which is the whole basis on which the default would be changed.
    """
    from benchmarks.validation.audit import cv_tol_floors

    rec = cv_tol_floors(name)
    loose = rec["by_tol"]["0.05"]
    assert loose["nominal"]["cost_vs_tightest"] > 0
    assert loose["shared"]["cost_vs_tightest"] > loose["nominal"]["cost_vs_tightest"]


@pytest.mark.slow
def test_a_loose_cv_tol_collapses_shared_onto_nominal_on_butanol():
    """A mechanism worth pinning: it makes the DESIGN 5.2 gap disappear.

    Every driven quartet of 1-butanol has exactly one torsion instance, so
    once model selection discards the hydrogen parameter sets the ``shared``
    design matrix becomes numerically identical to the ``nominal`` one.
    """
    from benchmarks.validation.audit import cv_tol_floors

    rec = cv_tol_floors("butanol")
    assert rec["by_tol"]["0.0001"]["shared_collapsed_onto_nominal"] is False
    assert rec["by_tol"]["0.05"]["shared_collapsed_onto_nominal"] is True
    assert rec["by_tol"]["0.05"]["shared"]["n_keys_with_terms"] == 2
