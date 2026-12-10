"""
The held-out stop and the shared-mode loop, on the rebuilt ground truth.

Pre-audit items 1 and 2.  These tests exercise the *real* grids and the real
GAFF2 topologies (committed fixtures, so no AmberTools is needed), which is
what makes them able to check the two claims that matter:

* ``ProductionFitter(instances=..., specs=...)`` -- the new shared-mode path
  the loop can now drive -- gives **the same fit as the reference
  configuration**, so the loop is not converging on a different model from
  the one the reports measure;
* a reserved point does not move a real ``shared`` fit, which is the no-leak
  claim on real data rather than on a synthetic surface.

They skip cleanly when the grids or the cached topologies are absent.

The measured distributions themselves live in
``reports/data/heldout_*.json`` and in
``reports/changes/part1_stopping_and_shared.md``; the last test here pins the
headline numbers of those files so a silent regeneration is noticed.
"""

from __future__ import annotations

import copy
import json
import os
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDS = os.path.join(REPO, "benchmarks", "ground_truth")
DATA = os.path.join(REPO, "reports", "data")

#: The reference floors (CHANGES_PRE_AUDIT, section 2 and section "Floor
#: definition"): type-level zeroing plus the type-level instance list,
#: geometries attached, **and since 2026-12-06 the basis minimum**
#: (``term_search="none"``; DESIGN 3.2a).  Updated from
#: ``{0.0092, 0.2158, 1.5006}`` -- the greedy search at the stored row order --
#: because the definition changed, not because a measurement moved.
#: Updated again on 2026-12-08, when the type-level ``E_MM`` sidecar became a
#: single point at ``geom_mm`` (audit A-P1,
#: ``reports/changes/ap1_sidecar.md``) -- from ``{0.0042, 0.2085, 1.4986}``.
#: Two separate deliberate changes, two separate restatements; ccssco moved by
#: 5e-6 and so is unchanged at this tolerance.
#: Updated a third time on 2026-12-09, when every grid's ``E_MM`` was made the
#: lowest restrained minimum at its node (branch-consistency fix,
#: ``reports/changes/branch_consistent_emm.md``) -- from
#: ``{0.0039, 0.2024, 1.4986}``; butane moved by the sidecar's platform switch
#: only (2e-7) and is unchanged at this tolerance.
#: Updated a fourth time on 2026-12-10, when every grid's ``E_ref`` was made
#: the lowest restrained ANI-2x minimum at its node (the fourth floor change,
#: ``reports/changes/branch_consistent_eref.md``) -- from
#: ``{0.0039, 0.1877, 1.0258}``; butane did not move.  (1-butanol's 0.1872 was
#: within this tolerance of 0.1877, by 4.7e-4, so only ccssco failed.)
REFERENCE_FLOORS = {"butane": 0.0039, "butanol": 0.1872, "ccssco": 1.0055}

#: What ``reports/data/heldout_*.json`` was measured against.  Those sweeps
#: predate the definition change and have **not** been regenerated (they cost
#: minutes each and nothing in them depends on the floor except the ``floor``
#: and ``gap_at_stop`` fields, whose restatement is pure arithmetic and is in
#: ``CHANGES_PRE_AUDIT.md``).  Kept separate rather than conflated, so that a
#: regeneration is noticed instead of silently comparing two definitions.
RECORDED_FLOORS = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006}


def _case(name, geoms=True):
    if not os.path.isfile(os.path.join(GRIDS, f"{name}_grid.npz")):
        pytest.skip(f"ground-truth grid {name!r} not in this checkout")
    if not os.path.isfile(os.path.join(GRIDS, f"{name}_emm_typelevel.npz")):
        pytest.skip(f"type-level E_MM sidecar for {name!r} not in this checkout")
    if geoms and not os.path.isfile(os.path.join(GRIDS, f"{name}_geoms.npz")):
        pytest.skip(f"geometries for {name!r} not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached GAFF2 topology for {name!r}")
    gt = load_ground_truth(name, zeroing="type", with_geometries=geoms)
    return gt, sysinfo


def _shared_fitter(gt, sysinfo, cv_tol=None, ridge_auto=False,
                   term_search="none"):
    """The driver-side shared fitter.

    ``cv_tol=None`` keeps ``FitSettings``'s shipped default, which is what
    ``gtfit.consistent_full_grid_fit`` uses.  The floors in
    ``CHANGES_PRE_AUDIT`` were measured at that default, so any comparison
    against them has to be made there: ``cv_tol`` changes which terms the
    greedy search keeps, and on ccssco the difference between ``1e-4`` and
    ``0.01`` is worth 0.04 kcal/mol of full-grid RMSE.

    ``ridge_auto=False`` by default here **on purpose**.  Production defaults
    the automatic ridge penalty ON, because an unregularized ``shared`` export
    is not integrable; the benchmark floors are measured with it OFF, because a
    floor regularized toward zero is not a floor.  Comparing the driver with
    ``gtfit`` therefore has to disable it on both sides, or the comparison
    measures the penalty rather than the agreement of the two code paths.

    ``term_search="none"`` is the same argument, one field further
    (2026-12-06).  The published floor is now the basis minimum (DESIGN 3.2a),
    so a driver left at ``greedy`` would differ from ``gtfit``'s default by the
    *model selection* and the comparison would measure that instead of the two
    code paths agreeing.  Pass ``term_search="greedy"`` to compare the shipped
    configuration instead.
    """
    from dataclasses import replace

    from benchmarks.validation import gtfit
    from parametrizani2.driver import ProductionFitter
    from parametrizani2.types import FitSettings

    instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
    specs = gtfit.specs_from_grid(gt)
    base = replace(
        FitSettings(), design_mode="shared", angle_source="mm",
        ridge_auto=bool(ridge_auto), term_search=str(term_search),
    )
    if cv_tol is not None:
        base = replace(base, cv_tol=float(cv_tol))
    fitter = ProductionFitter(
        gt.d, settings=base, instances=instances, specs=specs
    )
    return fitter, instances, specs


# ==========================================================================
# item 2: the loop can now fit the model it ships
# ==========================================================================


@pytest.mark.parametrize("name", ["butane", "butanol", "ccssco"])
def test_the_drivers_shared_path_reproduces_the_reference_floor(name):
    """The new loop-side fitter and the report-side helper are one model.

    ``gtfit.consistent_full_grid_fit`` is what every pre-audit floor was
    measured with.  ``ProductionFitter(instances=..., specs=...)`` is the new
    path :class:`ActiveLoop` drives.  If they disagreed, the loop would be
    converging on something the reports never measured -- which is exactly
    the DESIGN 5.2 hazard, just moved rather than fixed.
    """
    from benchmarks.validation import gtfit

    gt, sysinfo = _case(name)
    _res, floor = gtfit.consistent_full_grid_fit(gt, sysinfo)
    assert floor == pytest.approx(REFERENCE_FLOORS[name], abs=5e-4), (
        f"{name}: the reference floor moved; CHANGES_PRE_AUDIT records "
        f"{REFERENCE_FLOORS[name]}"
    )

    fitter, instances, _specs = _shared_fitter(gt, sysinfo)
    points = gtfit.points_with_instances(
        gt, instances, "mm", include_geometries=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fitter.fit(points)
    corr = fitter.correction_on_points(fit, [p for p in points if p.ok])
    model = np.asarray(gt.e_mm, dtype=float)[gt.mask()] + corr
    rmse = float(
        np.sqrt(
            np.mean(
                (
                    (np.asarray(gt.e_ref)[gt.mask()] - np.mean(np.asarray(gt.e_ref)[gt.mask()]))
                    - (model - np.mean(model))
                )
                ** 2
            )
        )
    )
    assert rmse == pytest.approx(floor, abs=5e-4), (
        f"{name}: the driver's shared path gives {rmse:.4f} where the "
        f"reference configuration gives {floor:.4f}"
    )


@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_a_real_shared_fitter_refuses_the_analytic_grid(name):
    """DESIGN 5.2, on a real molecule.

    The non-driven instances' angles do not exist at an uncomputed node, so
    ``evaluate`` -- the analytic full-grid convergence metric -- has no value
    to return and says so.  This is the structural obstruction the item was
    asked to check; it is real, and it is now enforced rather than described.
    """
    from benchmarks.validation import gtfit

    gt, sysinfo = _case(name)
    fitter, instances, _specs = _shared_fitter(gt, sysinfo)
    assert fitter.supports_grid_evaluation is False
    with pytest.raises(ValueError, match="no value at an uncomputed node"):
        fitter.evaluate(object(), np.zeros((4, gt.d)))

    # the nominal fitter on the same molecule *can* be evaluated there, which
    # is why the shipped loop converges on nominal in the first place
    from parametrizani2.driver import ProductionFitter
    from parametrizani2.types import FitSettings

    nom = ProductionFitter(
        gt.d,
        quartet_keys=[s.quartet_key for s in gtfit.specs_from_grid(gt)],
        settings=FitSettings(design_mode="nominal", angle_source="mm"),
    )
    assert nom.supports_grid_evaluation is True
    # and the two have different parameter counts, which is the gap itself
    assert fitter.n_free_params != nom.n_free_params


def test_correction_on_points_sums_over_every_instance():
    """``shared`` really is the instance sum, not the driven torsion alone."""
    from benchmarks.validation import gtfit
    from parametrizani2.fitting import amber_correction

    gt, sysinfo = _case("butanol")
    fitter, instances, _specs = _shared_fitter(gt, sysinfo)
    points = gtfit.points_with_instances(
        gt, instances, "mm", include_geometries=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fitter.fit(points)
    usable = [p for p in points if p.ok]
    got = fitter.correction_on_points(fit, usable)

    table = gtfit.measure_instance_angles(gt, instances, "mm")[gt.mask()]
    blocks = gtfit.angle_blocks_for(instances, table)
    want = amber_correction(
        fit.parameter_sets,
        {k: v for k, v in blocks.items() if k in fit.parameter_sets},
    )
    assert np.allclose(got, want, atol=1e-9)
    # a block really does have more than one column: this is the sum DESIGN
    # 3.4 is about, and it is what makes an analytic grid value impossible
    assert max(v.shape[1] for v in blocks.values()) > 1


# ==========================================================================
# item 1: no leak, on real data
# ==========================================================================


def test_poisoning_the_reserve_does_not_move_a_real_shared_fit():
    from benchmarks.validation import gtfit
    from parametrizani2.driver import (
        HeldOutSettings,
        HeldOutSplit,
        assert_no_leak,
        heldout_rmse,
    )

    gt, sysinfo = _case("butanol")
    fitter, instances, _specs = _shared_fitter(gt, sysinfo)
    points = gtfit.points_with_instances(
        gt, instances, "mm", include_geometries=True
    )
    # relabel by draw rank, which is what the split keys on
    sample = []
    for rank, p in enumerate(points[:150]):
        q = copy.copy(p)
        q.point_id = rank
        sample.append(q)

    split = HeldOutSplit(HeldOutSettings())
    train, held = split.partition(sample)
    assert 20 <= len(held) <= 30
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = fitter.fit(train)
    assert_no_leak(clean, train, held)

    poisoned = []
    for p in sample:
        if not split.is_heldout(p.point_id):
            poisoned.append(p)
            continue
        q = copy.copy(p)
        q.e_ref = 5.0e5
        q.e_mm = -2.0e5
        poisoned.append(q)
    train2, held2 = split.partition(poisoned)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dirty = fitter.fit(train2)

    assert dirty.rmse_train == clean.rmse_train
    assert set(dirty.parameter_sets) == set(clean.parameter_sets)
    for key, ps in clean.parameter_sets.items():
        other = dirty.parameter_sets[key]
        assert [t.periodicity for t in other.terms] == [
            t.periodicity for t in ps.terms
        ]
        for a, bb in zip(ps.terms, other.terms):
            assert a.pk == bb.pk and a.phase == bb.phase, key
    # the poison is visible exactly where it should be
    assert abs(
        heldout_rmse(clean, fitter, train, held)
        - heldout_rmse(dirty, fitter, train2, held2)
    ) > 1.0


def test_the_heldout_rule_fires_at_d1_with_a_d1_sized_reserve():
    """d = 1, where the grid is 36 nodes and the rule has almost no room.

    The shipped defaults **cannot** fire here: a 1/6 reserve of a 36-node
    grid is 6 points, below ``min_heldout = 8``.  That is reported as a
    limitation of the d = 1 benchmark rather than worked around; with the
    reserve shrunk to fit, the rule does fire, at N = 25-33 of the 36
    available -- i.e. it saves almost nothing at d = 1, which is the honest
    conclusion there.
    """
    from benchmarks.validation.heldout_stopping import run_one
    from parametrizani2.driver import HeldOutSettings

    _case("butane")  # skip early if the fixtures are missing
    shipped = run_one(
        "butane", seed=0, modes=("shared",), heldout=HeldOutSettings(),
        with_corr_arm=False,
    )
    assert shipped["arms"]["heldout/shared"]["stop_n"] is None, (
        "the shipped defaults should NOT be able to fire on a 36-node grid"
    )

    small = run_one(
        "butane", seed=0, modes=("shared",),
        heldout=HeldOutSettings(
            fraction=0.2, min_heldout=5, max_heldout=5, window=5
        ),
        with_corr_arm=False,
    )
    arm = small["arms"]["heldout/shared"]
    assert arm["stop_n"] is not None, "the d=1-sized reserve should fire"
    assert 20 <= arm["stop_n"] <= 36
    assert arm["gap_at_stop"] < 0.15


# ==========================================================================
# the recorded measurements
# ==========================================================================


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ["butane", "butanol", "ccssco"])
def test_the_recorded_heldout_measurement_says_what_the_report_says(name):
    """Guard the artifacts the fragment's tables are read from.

    The point is not to re-derive the numbers (that costs minutes) but to
    notice if the JSON is regenerated with different settings or different
    floors, which would silently desynchronise the report from the data.
    """
    path = os.path.join(DATA, f"heldout_{name}.json")
    if not os.path.isfile(path):
        pytest.skip(f"{path} not in this checkout")
    with open(path) as fh:
        res = json.load(fh)
    assert res["molecule"] == name
    # the recorded sweep predates the floor definition change, so it is
    # checked against the definition it was measured with -- and the two are
    # asserted to stand in the right relation, so a regeneration is noticed
    assert res["floor_shared"] == pytest.approx(
        RECORDED_FLOORS[name], abs=5e-4
    )
    assert RECORDED_FLOORS[name] > REFERENCE_FLOORS[name], (
        f"{name}: the superseded greedy floor must be above the basis "
        "minimum that replaced it; if it is not, the bound is not one"
    )
    arm = res["arms"]["heldout/shared"]
    assert arm["n_runs"] >= (8 if name == "ccssco" else 20)
    if name == "ccssco":
        # the headline of item 1: the rule fires at d = 3, where the
        # specified correction-change rule never did
        assert arm["n_fired"] == arm["n_runs"], (
            "the held-out rule is claimed to fire in every d=3 run"
        )
        old = res["arms"].get("corr_change/nominal")
        assert old is not None and old["n_fired"] == 0, (
            "the specified rule is claimed never to fire at d=3"
        )
        # and the d=3 reference noise floor is ~0.12, so nothing below that
        # may be reported as resolved
        assert arm["gap_at_stop"]["median"] > 0.12
